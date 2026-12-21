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

// Fused BF16xBF16 -> FP32 accumulate -> RN BF16 convert on MLU.
__mlu_func__ void conv_bf16_to_bf16_rn(bfloat16_t* dst,
                                       const bfloat16_t* src,
                                       const bfloat16_t* kernel,
                                       int32_t ci,
                                       int32_t hi,
                                       int32_t co) {
#if __BANG_ARCH__ >= 500
  __asm__ volatile(
      "conv.nram.rn.f32.bf16.bf16 [%[dst]], [%[src]], [%[kernel]], "
      "%[src_channel], %[src_height], 1, 1, 1, 1, 1, %[dst_channel], "
      ".cvt.dst.rn.bf16();\n\t"
      :
      : [dst] "r"(dst),
        [src] "r"(src),
        [kernel] "r"(kernel),
        [src_channel] "r"(ci),
        [src_height] "r"(hi),
        [dst_channel] "r"(co)
      : "memory");
#else
  __bang_conv(
      reinterpret_cast<float*>(dst), src, kernel, ci, hi, 1, 1, 1, 1, 1, co);
#endif
}

// Fine-grained intra-core queue sync helpers.
__mlu_func__ void sync_io_to_mv() {
  __asm__ volatile("sync.pio.cmv;\n\t" ::: "memory");
}
__mlu_func__ void sync_mv_to_io() {
  __asm__ volatile("sync.pmv.cio;\n\t" ::: "memory");
}
__mlu_func__ void sync_io_to_simd() {
  __asm__ volatile("sync.pio.csimd;\n\t" ::: "memory");
}
__mlu_func__ void sync_io_mv_to_simd() {
  __asm__ volatile("sync.pio.pmv.csimd;\n\t" ::: "memory");
}
__mlu_func__ void sync_simd_to_io() {
  __asm__ volatile("sync.psimd.cio;\n\t" ::: "memory");
}
__mlu_func__ void sync_simd_to_mv() {
  __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
}
__mlu_func__ void sync_simd_to_mv_io() {
  __asm__ volatile("sync.psimd.cmv.cio;\n\t" ::: "memory");
}
__mlu_func__ void sync_mv_to_simd() {
  __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
}

// Compact helper to copy 2D BF16 rows from GDRAM to NRAM (or SRAM).
__mlu_func__ void copy_rows_gdram(bfloat16_t* dst,
                                  const View& src_view,
                                  int64_t row_off,
                                  int32_t cols,
                                  int32_t rows,
                                  mluMemcpyDirection_t dir) {
  const auto* src = static_cast<const bfloat16_t*>(src_view.data) +
                    row_off * src_view.stride[0];
  const uint32_t row_bytes = static_cast<uint32_t>(cols) * sizeof(bfloat16_t);
  if (src_view.stride[0] == cols) {
    __memcpy_async(dst, src, static_cast<uint32_t>(rows) * row_bytes, dir);
  } else {
    __memcpy_async(
        dst,
        src,
        row_bytes,
        dir,
        row_bytes,
        static_cast<uint32_t>(src_view.stride[0]) * sizeof(bfloat16_t),
        static_cast<uint32_t>(rows - 1));
  }
}

#include "kernels/mlu/bangc/src/qwen_qsa_projection/decode_iq.h"

// Compact helper to store a feature slice of a head into output or paged/dense
// cache. Designed for single call site per kernel to minimize I-Cache pressure.
template <int32_t Rows>
__mlu_func__ void store_slice_output(const QsaProjectionParams& p,
                                     const Head& head,
                                     int32_t feat_start,
                                     int32_t feat_len,
                                     bool write_index_rope,
                                     bool metadata_prefetched,
                                     int64_t row_start,
                                     int32_t valid_rows,
                                     const bfloat16_t* projected,
                                     bfloat16_t* cosine,
                                     bfloat16_t* sine,
                                     bfloat16_t* packed_rope,
                                     int64_t* cached_slots,
                                     uint64_t* scatter_offsets,
                                     uint8_t* scatter_mask) {
  const uint32_t feat_bytes =
      static_cast<uint32_t>(feat_len) * sizeof(bfloat16_t);
  if (head.role == 0 || head.role == 2 || head.role == 4) {
    sync_simd_to_io();
    auto* output = static_cast<bfloat16_t*>(
        head.role == 0 ? p.query : (head.role == 2 ? p.index_query : p.gate));
    const int64_t stride =
        int64_t{head.role == 2 ? p.index_heads : p.q_heads} * head.width;
    __memcpy_async(output + row_start * stride +
                       int64_t{head.head} * head.width + feat_start,
                   projected,
                   feat_bytes,
                   NRAM2GDRAM,
                   static_cast<uint32_t>(stride) * sizeof(bfloat16_t),
                   feat_bytes,
                   static_cast<uint32_t>(valid_rows - 1));
    return;
  }

  const View cache = head.role == 1
                         ? p.key_cache
                         : (head.role == 5 ? p.value_cache : p.index_cache);
  const uint32_t rope_bytes =
      static_cast<uint32_t>(p.rotary_dim) * sizeof(bfloat16_t);
  if (!metadata_prefetched) {
    __sync();
    if (!p.dense_cache) {
      const uint32_t slot_bytes =
          p.slots.int64 ? sizeof(int64_t) : sizeof(int32_t);
      const auto* slot_source = static_cast<const char*>(p.slots.data) +
                                row_start * p.slots.stride[0] * slot_bytes;
      __memcpy_async(cached_slots,
                     slot_source,
                     slot_bytes,
                     GDRAM2NRAM,
                     slot_bytes,
                     static_cast<uint32_t>(p.slots.stride[0]) * slot_bytes,
                     static_cast<uint32_t>(valid_rows - 1));
    }
    if (write_index_rope) {
      copy_rows_gdram(
          cosine, p.cosine, row_start, p.rotary_dim, valid_rows, GDRAM2NRAM);
      copy_rows_gdram(
          sine, p.sine, row_start, p.rotary_dim, valid_rows, GDRAM2NRAM);
    }
  }
  __sync();

  const int32_t packed_rope_elems = 2 * p.rotary_dim;
  const uint32_t packed_rope_bytes =
      static_cast<uint32_t>(packed_rope_elems) * sizeof(bfloat16_t);
  if (write_index_rope) {
    __memcpy_async(packed_rope,
                   cosine,
                   rope_bytes,
                   NRAM2NRAM,
                   packed_rope_bytes,
                   rope_bytes,
                   static_cast<uint32_t>(valid_rows - 1));
    __memcpy_async(packed_rope + p.rotary_dim,
                   sine,
                   rope_bytes,
                   NRAM2NRAM,
                   packed_rope_bytes,
                   rope_bytes,
                   static_cast<uint32_t>(valid_rows - 1));
  }

  if (p.dense_cache) {
    const uint32_t destination_stride =
        static_cast<uint32_t>(cache.stride[2]) * sizeof(bfloat16_t);
    auto* destination = static_cast<bfloat16_t*>(cache.data) +
                        int64_t{head.head} * cache.stride[1] +
                        row_start * cache.stride[2];
    store_cache_rows(destination + feat_start,
                     projected,
                     feat_len,
                     destination_stride,
                     valid_rows);
    if (write_index_rope) {
      __sync();
      store_cache_rows(destination + p.index_dim,
                       packed_rope,
                       packed_rope_elems,
                       destination_stride,
                       valid_rows);
    }
    return;
  }

  // Paged cache path: fast power-of-2 page shift + hardware __scatter_async.
  const bool pow2_page = (p.page_shift >= 0);
  const int32_t page_shift = p.page_shift;
  const int64_t page_mask = static_cast<int64_t>(p.page_size) - 1;
  const int64_t max_slot = p.cache_pages * p.page_size;
  const int64_t s0_bytes =
      cache.stride[0] * static_cast<int64_t>(sizeof(bfloat16_t));
  const int64_t s2_bytes =
      cache.stride[2] * static_cast<int64_t>(sizeof(bfloat16_t));
  const int64_t head_bytes = int64_t{head.head} * cache.stride[1] *
                             static_cast<int64_t>(sizeof(bfloat16_t));

  const int32_t mask_bytes = (valid_rows + 7) >> 3;
  for (int32_t b = 0; b < mask_bytes; ++b) {
    scatter_mask[b] = 0;
  }
  int32_t valid_count = 0;
  for (int32_t r = 0; r < valid_rows; ++r) {
    const int64_t slot = cached_slot_at(p, cached_slots, row_start, r);
    if (slot >= 0 && slot < max_slot) {
      const int64_t page =
          pow2_page ? (slot >> page_shift) : (slot / p.page_size);
      const int64_t off_in_page =
          pow2_page ? (slot & page_mask) : (slot % p.page_size);
      scatter_offsets[r] = static_cast<uint64_t>(page * s0_bytes + head_bytes +
                                                 off_in_page * s2_bytes);
      scatter_mask[r >> 3] |= static_cast<uint8_t>(1u << (r & 7));
      ++valid_count;
    } else {
      scatter_offsets[r] = 0;
    }
  }
  if (valid_count == 0) {
    return;
  }
  __sync();
  if (valid_rows == 1) {
    auto* dst_base = static_cast<char*>(cache.data) + scatter_offsets[0];
    __memcpy_async(dst_base + feat_start * sizeof(bfloat16_t),
                   projected,
                   feat_bytes,
                   NRAM2GDRAM);
    if (write_index_rope) {
      __memcpy_async(dst_base + p.index_dim * sizeof(bfloat16_t),
                     packed_rope,
                     packed_rope_bytes,
                     NRAM2GDRAM);
    }
    return;
  }
  __scatter_async(
      static_cast<char*>(cache.data) + feat_start * sizeof(bfloat16_t),
      projected,
      scatter_offsets,
      scatter_mask,
      feat_bytes,
      NRAM2GDRAM,
      feat_bytes,
      static_cast<uint32_t>(valid_rows));
  if (write_index_rope) {
    __scatter_async(
        static_cast<char*>(cache.data) + p.index_dim * sizeof(bfloat16_t),
        packed_rope,
        scatter_offsets,
        scatter_mask,
        packed_rope_bytes,
        NRAM2GDRAM,
        packed_rope_bytes,
        static_cast<uint32_t>(valid_rows));
  }
}

// Feature-split short-query kernel for T <= Rows (whole K = KTile, Union1).
// v005: Compact single-store-site layout to eliminate I-Cache thrashing.
template <int32_t Rows,
          int32_t KTile,
          int32_t WeightFeatures,
          bool DecodeIQ = false>
__mlu_global__ void projection_prepare_device_short(QsaProjectionParams p,
                                                    ShortSplitPlan plan) {
  static_assert(Rows % 64 == 0 && Rows <= kMaxDim,
                "Query slots must reserve complete WRAM channel atoms");
  static_assert(KTile % 32 == 0, "BF16 K must align to a matrix atom");
  static_assert(
      WeightFeatures % 16 == 0 && WeightFeatures <= kShortSplitMaxSliceFeatures,
      "Weight feature tiles must align to 16 features");
  __mlu_shared__ bfloat16_t shared_x[Rows * KTile]
      __attribute__((aligned(128)));
  __mlu_shared__ float shared_sum[kShortSplitMaxCoresPerCluster * Rows]
      __attribute__((aligned(128)));
  __nram__ float rope_scratch[kRopeScratchPlanes * kRopeChunkElements]
      __attribute__((aligned(128)));
  __nram__ bfloat16_t matrix_input[2 * WeightFeatures * KTile]
      __attribute__((aligned(128)));
  __nram__ float accum[Rows * kShortSplitMaxSliceFeatures]
      __attribute__((aligned(128)));
  __nram__ bfloat16_t projected_storage[Rows * kShortSplitMaxSliceFeatures]
      __attribute__((aligned(128)));
  __nram__ float gamma[kShortSplitMaxSliceFeatures]
      __attribute__((aligned(128)));
  __nram__ float reduction[Rows] __attribute__((aligned(128)));
  __nram__ float sum_scratch[kShortSplitMaxCoresPerCluster * Rows]
      __attribute__((aligned(128)));
  __nram__ int64_t cached_slots[Rows] __attribute__((aligned(128)));
  __nram__ uint64_t scatter_offsets[Rows] __attribute__((aligned(128)));
  __nram__ uint8_t scatter_mask[32] __attribute__((aligned(128)));
  __wram__ bfloat16_t resident_query[Rows * KTile]
      __attribute__((aligned(128)));

  const int32_t cluster_id = static_cast<int32_t>(taskIdY);
  const bool cluster_has_norm =
      cluster_id < plan.num_clusters && plan.cluster_has_norm[cluster_id] != 0;
  const int32_t valid_rows = static_cast<int32_t>(p.rows);

  if (__is_mpu()) {
    copy_rows_gdram(shared_x, p.input, 0, KTile, valid_rows, GDRAM2SRAM);
    __sync();
    __sync_cluster();
    if (cluster_has_norm) {
      __sync_cluster();
    }
    return;
  }

  const int32_t ipu_idx = cluster_id * plan.cores_per_cluster + coreId;
  const int32_t num_slices =
      (cluster_id < plan.num_clusters && coreId < plan.cores_per_cluster)
          ? static_cast<int32_t>(plan.slice_count[ipu_idx])
          : 0;
  if (num_slices == 0) {
    __sync_cluster();
    if (cluster_has_norm) {
      __sync_cluster();
    }
    return;
  }

  constexpr int64_t kWeightStageElements = int64_t{WeightFeatures} * KTile;

  // Unconditional MPU-shared X: MPU loads X once GDRAM->SRAM (4x less HBM
  // read) while IPUs immediately start loading W0 GDRAM->NRAM at t=0. After
  // the barrier, IPUs pack SRAM->WRAM in parallel with loading W1.
  const ShortSlice slice0 = plan.slices[ipu_idx][0];
  const Head head0 = describe(p, slice0.head_id);
  const View weight0 = weight_for_head(p, head0);
  const int32_t f0 = std::min<int32_t>(slice0.feat_len, WeightFeatures);
  copy_rows_gdram(matrix_input,
                  weight0,
                  head0.column + slice0.feat_start,
                  KTile,
                  f0,
                  GDRAM2NRAM);
  __sync_cluster();
  __bang_load_matrix_async(resident_query,
                           shared_x,
                           SRAM2WRAM,
                           static_cast<uint32_t>(valid_rows),
                           KTile,
                           KTile * sizeof(bfloat16_t));

  constexpr int32_t kRopePlaneElems = Rows * (kMaxDim / 2);
  auto* normed = reinterpret_cast<float*>(matrix_input);
  auto* cosine = matrix_input + Rows * kShortSplitMaxSliceFeatures * 2;
  auto* sine = cosine + kRopePlaneElems;
  auto* rotated = sine + kRopePlaneElems;

  for (int32_t s = 0; s < num_slices; ++s) {
    const ShortSlice slice = plan.slices[ipu_idx][s];
    const Head head = describe(p, slice.head_id);
    const View weight = weight_for_head(p, head);
    const int32_t feat_start = static_cast<int32_t>(slice.feat_start);
    const int32_t feat_len = static_cast<int32_t>(slice.feat_len);
    const int32_t feature_tiles =
        (feat_len + WeightFeatures - 1) / WeightFeatures;

    if (s > 0) {
      copy_rows_gdram(matrix_input,
                      weight,
                      head.column + feat_start,
                      KTile,
                      std::min(feat_len, WeightFeatures),
                      GDRAM2NRAM);
    }

    const bool is_norm = (slice.norm_group != 0);
    const bool is_cache_role =
        (head.role == 1 || head.role == 3 || head.role == 5);
    const bool write_index_rope = (slice.flags & kSliceFlagWriteIndexRope) != 0;
    const bool prefetch_slots = is_cache_role && !p.dense_cache;

    for (int32_t step = 0; step < feature_tiles; ++step) {
      const int32_t f_off = step * WeightFeatures;
      const int32_t features = std::min(WeightFeatures, feat_len - f_off);
      const auto* weight_tile =
          matrix_input + (step & 1) * kWeightStageElements;
      auto* feature_out = projected_storage + f_off * valid_rows;

      if (step == 0) {
        if (s == 0) {
          sync_io_mv_to_simd();
        } else {
          sync_io_to_simd();
        }
      } else {
        sync_io_to_simd();
        sync_simd_to_io();
      }

      if (step + 1 < feature_tiles) {
        const int32_t next_f_off = (step + 1) * WeightFeatures;
        const int32_t next_f = std::min(WeightFeatures, feat_len - next_f_off);
        copy_rows_gdram(matrix_input + ((step + 1) & 1) * kWeightStageElements,
                        weight,
                        head.column + feat_start + next_f_off,
                        KTile,
                        next_f,
                        GDRAM2NRAM);
      } else {
        if (is_norm) {
          const float* weights =
              head.role == 0 ? p.q_gamma
                             : (head.role == 1 ? p.k_gamma : p.iq_gamma);
          __memcpy_async(gamma,
                         weights + feat_start,
                         static_cast<uint32_t>(feat_len) * sizeof(float),
                         GDRAM2NRAM);
        }
        if (prefetch_slots) {
          const uint32_t slot_bytes =
              p.slots.int64 ? sizeof(int64_t) : sizeof(int32_t);
          __memcpy_async(cached_slots,
                         p.slots.data,
                         slot_bytes,
                         GDRAM2NRAM,
                         slot_bytes,
                         static_cast<uint32_t>(p.slots.stride[0]) * slot_bytes,
                         static_cast<uint32_t>(valid_rows - 1));
        }
      }

      conv_bf16_to_bf16_rn(feature_out,
                           weight_tile,
                           resident_query,
                           KTile,
                           features,
                           valid_rows);
    }

    const bfloat16_t* to_store = projected_storage;
    if (is_norm) {
      __bang_bfloat162float(normed, projected_storage, valid_rows * feat_len);
      __bang_mul(accum, normed, normed, valid_rows * feat_len);
      __bang_sumpool(
          reduction, accum, valid_rows, 1, feat_len, 1, feat_len, 1, 1);
      sync_simd_to_mv_io();
      __memcpy_async(shared_sum + coreId * Rows,
                     reduction,
                     static_cast<uint32_t>(valid_rows) * sizeof(float),
                     NRAM2SRAM);
      if (feat_start == 0) {
        copy_rows_gdram(
            cosine, p.cosine, 0, p.rotary_dim, valid_rows, GDRAM2NRAM);
        copy_rows_gdram(sine, p.sine, 0, p.rotary_dim, valid_rows, GDRAM2NRAM);
      }
      __sync();
      __sync_cluster();

      __memcpy_async(sum_scratch,
                     shared_sum,
                     kShortSplitMaxCoresPerCluster * Rows * sizeof(float),
                     SRAM2NRAM);
      sync_mv_to_simd();
      bool first = true;
      for (int32_t m = 0; m < kShortSplitMaxCoresPerCluster; ++m) {
        if ((slice.group_mask & (1u << m)) == 0) continue;
        if (first) {
          __memcpy_async(reduction,
                         sum_scratch + m * Rows,
                         static_cast<uint32_t>(valid_rows) * sizeof(float),
                         NRAM2NRAM);
          sync_mv_to_simd();
          first = false;
        } else {
          __bang_add(reduction, reduction, sum_scratch + m * Rows, valid_rows);
        }
      }
      __bang_mul_scalar(reduction, reduction, 1.0f / head.width, valid_rows);
      __bang_add_scalar(reduction, reduction, p.eps, valid_rows);
      __bang_rsqrt(reduction, reduction, valid_rows);
      __bang_cycle_mul(
          normed, normed, reduction, valid_rows * feat_len, valid_rows);
      if (valid_rows == 1) {
        __bang_mul(accum, normed, gamma, feat_len);
      } else {
        __bang_transpose(accum, normed, feat_len, valid_rows);
        __bang_cycle_mul(accum, accum, gamma, valid_rows * feat_len, feat_len);
      }
      __bang_float2bfloat16(projected_storage, accum, valid_rows * feat_len);

      if (feat_start == 0) {
        auto* rope_input = reinterpret_cast<bfloat16_t*>(accum);
        auto* signs = reinterpret_cast<bfloat16_t*>(gamma);
        const int32_t rotary_half = static_cast<uint32_t>(p.rotary_dim) >> 1;
        const uint32_t rope_bytes =
            static_cast<uint32_t>(p.rotary_dim) * sizeof(bfloat16_t);
        const uint32_t row_bytes =
            static_cast<uint32_t>(feat_len) * sizeof(bfloat16_t);
        const uint32_t segs = static_cast<uint32_t>(valid_rows - 1);
        sync_simd_to_mv();
        if (feat_len != p.rotary_dim) {
          __memcpy_async(rope_input,
                         projected_storage,
                         rope_bytes,
                         NRAM2NRAM,
                         rope_bytes,
                         row_bytes,
                         segs);
        }
        __memcpy_async(rotated,
                       projected_storage + rotary_half,
                       rope_bytes >> 1,
                       NRAM2NRAM,
                       rope_bytes,
                       row_bytes,
                       segs);
        __memcpy_async(rotated + rotary_half,
                       projected_storage,
                       rope_bytes >> 1,
                       NRAM2NRAM,
                       rope_bytes,
                       row_bytes,
                       segs);
        __bang_write_value(signs, rotary_half, static_cast<bfloat16_t>(-1.0f));
        __bang_write_value(
            signs + rotary_half, rotary_half, static_cast<bfloat16_t>(1.0f));
        sync_io_mv_to_simd();
        __bang_cycle_mul(
            rotated, rotated, signs, valid_rows * p.rotary_dim, p.rotary_dim);
        bfloat16_t* rope_io =
            (feat_len == p.rotary_dim) ? projected_storage : rope_input;
        apply_rope_final_bf16(rope_io,
                              rope_io,
                              rotated,
                              cosine,
                              sine,
                              rope_scratch,
                              valid_rows * p.rotary_dim);
        if (feat_len != p.rotary_dim) {
          sync_simd_to_mv();
          __memcpy_async(projected_storage,
                         rope_input,
                         rope_bytes,
                         NRAM2NRAM,
                         row_bytes,
                         rope_bytes,
                         segs);
          sync_mv_to_io();
        }
      }
    } else {
      if (s == 0 && cluster_has_norm) {
        __sync_cluster();
      }
      if (DecodeIQ && head.role == 2) {
        prepare_iq<2560>(p,
                         projected_storage,
                         matrix_input,
                         gamma,
                         rope_scratch,
                         valid_rows,
                         valid_rows);
      } else if (valid_rows > 1) {
        auto* row_major = reinterpret_cast<bfloat16_t*>(accum);
        __bang_transpose(row_major, projected_storage, feat_len, valid_rows);
        to_store = row_major;
      }
      if (write_index_rope) {
        sync_simd_to_io();
        copy_rows_gdram(
            cosine, p.cosine, 0, p.rotary_dim, valid_rows, GDRAM2NRAM);
        copy_rows_gdram(sine, p.sine, 0, p.rotary_dim, valid_rows, GDRAM2NRAM);
      }
    }

    // Single store_slice_output call site to keep kernel code compact in
    // I-Cache.
    store_slice_output<Rows>(p,
                             head,
                             feat_start,
                             feat_len,
                             !is_norm && write_index_rope,
                             prefetch_slots || (!is_norm && write_index_rope),
                             0,
                             valid_rows,
                             to_store,
                             cosine,
                             sine,
                             rotated,
                             cached_slots,
                             scatter_offsets,
                             scatter_mask);
    __sync();
  }
}

// Cluster-shared weight-reuse short-query kernel for 65 <= T < 224 (Union1).
// v008: Full-SRAM weight streaming (<=352 features = 1760 KiB in 2 MiB SRAM):
// MPU bursts all cluster weights continuously with only 2-3 cluster barriers
// total, while IPUs double-buffer SRAM->NRAM with fine-grained MV/SIMD sync.
template <int32_t Rows, int32_t KTile, int32_t WeightFeatures>
__mlu_global__ void projection_prepare_device_short(QsaProjectionParams p,
                                                    ShortClusterPlan plan) {
  static_assert(Rows % 64 == 0 && Rows <= kMaxDim,
                "Query slots must reserve complete WRAM channel atoms");
  static_assert(KTile % 32 == 0, "BF16 K must align to a matrix atom");
  static_assert(WeightFeatures % 32 == 0 && WeightFeatures <= kMaxDim,
                "Weight feature tiles must align to a matrix atom");
  __mlu_shared__ bfloat16_t shared_weight[kShortClusterMaxSramFeatures * KTile]
      __attribute__((aligned(128)));
  __nram__ float rope_scratch[kRopeScratchPlanes * kRopeChunkElements]
      __attribute__((aligned(128)));
  __nram__ bfloat16_t matrix_input[2 * WeightFeatures * KTile]
      __attribute__((aligned(128)));
  __nram__ float accum[Rows * kMaxDim] __attribute__((aligned(128)));
  __nram__ bfloat16_t projected_storage[Rows * kMaxDim]
      __attribute__((aligned(128)));
  __nram__ float gamma[kMaxDim] __attribute__((aligned(128)));
  __nram__ float reduction[Rows] __attribute__((aligned(128)));
  __nram__ int64_t cached_slots[Rows] __attribute__((aligned(128)));
  __nram__ uint64_t scatter_offsets[Rows] __attribute__((aligned(128)));
  __nram__ uint8_t scatter_mask[32] __attribute__((aligned(128)));
  __wram__ bfloat16_t resident_query[Rows * KTile]
      __attribute__((aligned(128)));

  const int32_t cluster_id = static_cast<int32_t>(taskIdY);
  if (cluster_id >= plan.num_clusters) {
    return;
  }
  const int32_t num_slices = static_cast<int32_t>(plan.slice_count[cluster_id]);
  if (num_slices == 0) {
    return;
  }

  int32_t slice_sram_off[kShortSplitMaxSlicesPerCore];
  int32_t sram_cursor = 0;
  for (int32_t s = 0; s < num_slices; ++s) {
    slice_sram_off[s] = sram_cursor;
    sram_cursor += static_cast<int32_t>(plan.slices[cluster_id][s].feat_len);
  }

  auto mpu_load_range = [&](const ShortSlice& sl,
                            int32_t f_off,
                            int32_t f_cnt,
                            int32_t sram_feat_off) {
    if (f_cnt <= 0) return;
    const Head h = describe(p, sl.head_id);
    const View w = weight_for_head(p, h);
    copy_rows_gdram(shared_weight + int64_t{sram_feat_off} * KTile,
                    w,
                    h.column + sl.feat_start + f_off,
                    KTile,
                    f_cnt,
                    GDRAM2SRAM);
  };

  const ShortSlice slice0 = plan.slices[cluster_id][0];
  const int32_t s0_len = static_cast<int32_t>(slice0.feat_len);
  const int32_t first_burst = std::min<int32_t>(s0_len, 2 * WeightFeatures);
  const bool has_s0_tail = (s0_len > first_burst);

  const int32_t active_cores = plan.cores_per_cluster;
  const int64_t rows_per_core = (p.rows + active_cores - 1) / active_cores;
  const int64_t row_start = int64_t{coreId} * rows_per_core;
  const int32_t valid_rows =
      __is_ipu() ? static_cast<int32_t>(std::max<int64_t>(
                       0, std::min<int64_t>(rows_per_core, p.rows - row_start)))
                 : 0;
  const bool live = __is_ipu() && valid_rows > 0;

  // Barrier 1: MPU bursts slice0[0..first_burst) GDRAM->SRAM while IPUs load X.
  if (__is_mpu()) {
    mpu_load_range(slice0, 0, first_burst, 0);
    __sync();
  }
  if (live) {
    copy_rows_gdram(
        matrix_input, p.input, row_start, KTile, valid_rows, GDRAM2NRAM);
    sync_io_to_mv();
    __bang_load_matrix_async(resident_query,
                             matrix_input,
                             NRAM2WRAM,
                             static_cast<uint32_t>(valid_rows),
                             KTile,
                             KTile * sizeof(bfloat16_t));
    __sync();
  }
  __sync_cluster();

  // MPU streams remaining weights across Barrier 2 (slice0 tail) and
  // Barrier 3 (all remaining slices s >= 1), then exits immediately!
  if (__is_mpu()) {
    if (has_s0_tail) {
      mpu_load_range(slice0, first_burst, s0_len - first_burst, first_burst);
      __sync();
      __sync_cluster();
    }
    if (num_slices > 1) {
      for (int32_t s = 1; s < num_slices; ++s) {
        const ShortSlice sl = plan.slices[cluster_id][s];
        mpu_load_range(
            sl, 0, static_cast<int32_t>(sl.feat_len), slice_sram_off[s]);
      }
      __sync();
      __sync_cluster();
    }
    return;
  }

  constexpr int64_t kWeightStageElements = int64_t{WeightFeatures} * KTile;
  auto* normed = reinterpret_cast<float*>(matrix_input);
  constexpr int32_t kNormedBf16 = Rows * kMaxDim * 2;
  constexpr int32_t kRopePlaneElems = Rows * (kMaxDim / 2);
  auto* cosine = matrix_input + kNormedBf16;
  auto* sine = cosine + kRopePlaneElems;
  auto* rotated = sine + kRopePlaneElems;
  auto* packed_rope = rotated + kRopePlaneElems;

  auto run_sram_gemm_range = [&](int32_t sram_feat_base,
                                 int32_t f_begin,
                                 int32_t f_end,
                                 bool is_final_range,
                                 bool is_norm,
                                 bool prefetch_slots,
                                 const Head& head,
                                 int32_t feat_len) {
    const int32_t span = f_end - f_begin;
    const int32_t tiles = (span + WeightFeatures - 1) / WeightFeatures;
    const int32_t f0 = std::min(WeightFeatures, span);
    __memcpy_async(matrix_input,
                   shared_weight + int64_t{sram_feat_base + f_begin} * KTile,
                   static_cast<uint32_t>(f0) * KTile * sizeof(bfloat16_t),
                   SRAM2NRAM);
    for (int32_t step = 0; step < tiles; ++step) {
      const int32_t stage = step & 1;
      const int32_t next = 1 - stage;
      const int32_t f_off = f_begin + step * WeightFeatures;
      const int32_t features = std::min(WeightFeatures, f_end - f_off);
      if (step == 0) {
        sync_mv_to_simd();
      } else {
        sync_mv_to_simd();
        sync_simd_to_mv();
      }
      if (step + 1 < tiles) {
        const int32_t next_f_off = f_begin + (step + 1) * WeightFeatures;
        const int32_t next_f = std::min(WeightFeatures, f_end - next_f_off);
        __memcpy_async(
            matrix_input + next * kWeightStageElements,
            shared_weight + int64_t{sram_feat_base + next_f_off} * KTile,
            static_cast<uint32_t>(next_f) * KTile * sizeof(bfloat16_t),
            SRAM2NRAM);
      } else if (is_final_range) {
        if (is_norm) {
          const float* weights =
              head.role == 0 ? p.q_gamma
                             : (head.role == 1 ? p.k_gamma : p.iq_gamma);
          __memcpy_async(gamma,
                         weights,
                         static_cast<uint32_t>(feat_len) * sizeof(float),
                         GDRAM2NRAM);
        }
        if (prefetch_slots) {
          const uint32_t slot_bytes =
              p.slots.int64 ? sizeof(int64_t) : sizeof(int32_t);
          const auto* slot_source = static_cast<const char*>(p.slots.data) +
                                    row_start * p.slots.stride[0] * slot_bytes;
          __memcpy_async(cached_slots,
                         slot_source,
                         slot_bytes,
                         GDRAM2NRAM,
                         slot_bytes,
                         static_cast<uint32_t>(p.slots.stride[0]) * slot_bytes,
                         static_cast<uint32_t>(valid_rows - 1));
        }
      }
      conv_bf16_to_bf16_rn(projected_storage + f_off * valid_rows,
                           matrix_input + stage * kWeightStageElements,
                           resident_query,
                           KTile,
                           features,
                           valid_rows);
    }
  };

  for (int32_t s = 0; s < num_slices; ++s) {
    const ShortSlice slice = plan.slices[cluster_id][s];
    const Head head = describe(p, slice.head_id);
    const int32_t feat_start = static_cast<int32_t>(slice.feat_start);
    const int32_t feat_len = static_cast<int32_t>(slice.feat_len);
    const bool is_norm = (slice.norm_group != 0);
    const bool is_cache_role =
        (head.role == 1 || head.role == 3 || head.role == 5);
    const bool write_index_rope = (slice.flags & kSliceFlagWriteIndexRope) != 0;
    const bool prefetch_slots = is_cache_role && !p.dense_cache;

    if (s == 0) {
      if (live) {
        run_sram_gemm_range(slice_sram_off[0],
                            0,
                            first_burst,
                            !has_s0_tail,
                            is_norm,
                            prefetch_slots,
                            head,
                            feat_len);
      }
      if (has_s0_tail) {
        __sync_cluster();
        if (live) {
          sync_simd_to_mv();
          run_sram_gemm_range(slice_sram_off[0],
                              first_burst,
                              feat_len,
                              true,
                              is_norm,
                              prefetch_slots,
                              head,
                              feat_len);
        }
      }
    } else {
      if (live) {
        run_sram_gemm_range(slice_sram_off[s],
                            0,
                            feat_len,
                            true,
                            is_norm,
                            prefetch_slots,
                            head,
                            feat_len);
      }
    }

    if (live) {
      const bfloat16_t* to_store = projected_storage;
      if (is_norm) {
        // Ensure last conv finished reading matrix_input before IO writes
        // cosine/sine into matrix_input + kNormedBf16.
        sync_simd_to_io();
        copy_rows_gdram(
            cosine, p.cosine, row_start, p.rotary_dim, valid_rows, GDRAM2NRAM);
        copy_rows_gdram(
            sine, p.sine, row_start, p.rotary_dim, valid_rows, GDRAM2NRAM);
        __bang_bfloat162float(normed, projected_storage, valid_rows * feat_len);
        __bang_mul(accum, normed, normed, valid_rows * feat_len);
        __bang_sumpool(
            reduction, accum, valid_rows, 1, feat_len, 1, feat_len, 1, 1);
        __bang_mul_scalar(reduction, reduction, 1.0f / feat_len, valid_rows);
        __bang_add_scalar(reduction, reduction, p.eps, valid_rows);
        __bang_rsqrt(reduction, reduction, valid_rows);
        __bang_cycle_mul(
            normed, normed, reduction, valid_rows * feat_len, valid_rows);
        __bang_transpose(accum, normed, feat_len, valid_rows);
        sync_io_to_simd();
        __bang_cycle_mul(accum, accum, gamma, valid_rows * feat_len, feat_len);
        __bang_float2bfloat16(projected_storage, accum, valid_rows * feat_len);

        auto* rope_input = reinterpret_cast<bfloat16_t*>(accum);
        auto* signs = reinterpret_cast<bfloat16_t*>(gamma);
        const int32_t rotary_half = static_cast<uint32_t>(p.rotary_dim) >> 1;
        const uint32_t rope_bytes =
            static_cast<uint32_t>(p.rotary_dim) * sizeof(bfloat16_t);
        const uint32_t row_bytes =
            static_cast<uint32_t>(feat_len) * sizeof(bfloat16_t);
        const uint32_t segs = static_cast<uint32_t>(valid_rows - 1);
        sync_simd_to_mv();
        __memcpy_async(rope_input,
                       projected_storage,
                       rope_bytes,
                       NRAM2NRAM,
                       rope_bytes,
                       row_bytes,
                       segs);
        __memcpy_async(rotated,
                       projected_storage + rotary_half,
                       rope_bytes >> 1,
                       NRAM2NRAM,
                       rope_bytes,
                       row_bytes,
                       segs);
        __memcpy_async(rotated + rotary_half,
                       projected_storage,
                       rope_bytes >> 1,
                       NRAM2NRAM,
                       rope_bytes,
                       row_bytes,
                       segs);
        __bang_write_value(signs, rotary_half, static_cast<bfloat16_t>(-1.0f));
        __bang_write_value(
            signs + rotary_half, rotary_half, static_cast<bfloat16_t>(1.0f));
        sync_io_mv_to_simd();
        __bang_cycle_mul(
            rotated, rotated, signs, valid_rows * p.rotary_dim, p.rotary_dim);
        apply_rope_final_bf16(rope_input,
                              rope_input,
                              rotated,
                              cosine,
                              sine,
                              rope_scratch,
                              valid_rows * p.rotary_dim);
        sync_simd_to_mv();
        __memcpy_async(projected_storage,
                       rope_input,
                       rope_bytes,
                       NRAM2NRAM,
                       row_bytes,
                       rope_bytes,
                       segs);
        sync_mv_to_io();
      } else {
        auto* row_major = reinterpret_cast<bfloat16_t*>(accum);
        if (write_index_rope) {
          sync_simd_to_io();
          copy_rows_gdram(cosine,
                          p.cosine,
                          row_start,
                          p.rotary_dim,
                          valid_rows,
                          GDRAM2NRAM);
          copy_rows_gdram(
              sine, p.sine, row_start, p.rotary_dim, valid_rows, GDRAM2NRAM);
        }
        __bang_transpose(row_major, projected_storage, feat_len, valid_rows);
        to_store = row_major;
      }
      store_slice_output<Rows>(p,
                               head,
                               feat_start,
                               feat_len,
                               !is_norm && write_index_rope,
                               prefetch_slots || (!is_norm && write_index_rope),
                               row_start,
                               valid_rows,
                               to_store,
                               cosine,
                               sine,
                               packed_rope,
                               cached_slots,
                               scatter_offsets,
                               scatter_mask);
      __sync();
    }
    if (s == 0 && num_slices > 1) {
      __sync_cluster();
    }
  }
}

// Original Block short-query kernel (retained for fallback).
template <int32_t Rows,
          int32_t KTile,
          int32_t KBlocks,
          int32_t WeightFeatures = kMaxDim,
          bool FuseIndexQuery = true>
__mlu_global__ void projection_prepare_device_short(QsaProjectionParams p,
                                                    int64_t jobs,
                                                    int64_t heads) {
  static_assert(Rows % 64 == 0 && Rows <= kMaxDim,
                "Query slots must reserve complete WRAM channel atoms");
  static_assert(KTile % 32 == 0 && KBlocks > 0,
                "BF16 input channels must align to a matrix atom");
  static_assert(WeightFeatures % 32 == 0 && WeightFeatures <= kMaxDim,
                "Weight feature tiles must align to a matrix atom");
  static_assert(
      Rows <= 2 * WeightFeatures,
      "Both weight stages hold query packing scratch before weights load");
  __nram__ float rope_scratch[kRopeScratchPlanes * kRopeChunkElements]
      __attribute__((aligned(128)));
  __nram__ bfloat16_t matrix_input[2 * WeightFeatures * KTile]
      __attribute__((aligned(128)));
  __nram__ float accum[Rows * kMaxDim] __attribute__((aligned(128)));
  __nram__ bfloat16_t projected_storage[Rows * kMaxDim]
      __attribute__((aligned(128)));
  __nram__ float gamma[kMaxDim] __attribute__((aligned(128)));
  __nram__ float reduction[Rows] __attribute__((aligned(128)));
  __nram__ int64_t cached_slots[Rows] __attribute__((aligned(128)));
  __nram__ uint64_t scatter_offsets[Rows] __attribute__((aligned(128)));
  __nram__ uint8_t scatter_mask[32] __attribute__((aligned(128)));
  __wram__ bfloat16_t resident_query[KBlocks * Rows * KTile]
      __attribute__((aligned(128)));
  auto* normed = reinterpret_cast<float*>(matrix_input);
  constexpr int32_t kRopeCapacity = Rows * kMaxDim / 2;
  auto* cosine = reinterpret_cast<bfloat16_t*>(accum) + kRopeCapacity;
  auto* sine = cosine + kRopeCapacity;
  auto* rotated = sine + kRopeCapacity;
  const int64_t stage_elements = int64_t{Rows} * KTile / __wram_num__;
  const int32_t blocks = static_cast<int32_t>(p.hidden / KTile);
  for (int64_t job = taskId; job < jobs; job += taskDim) {
    const int64_t row_start = (job / heads) * Rows;
    const Head head = describe(p, job % heads);
    const View weight = weight_for_head(p, head);
    const int32_t valid_rows =
        static_cast<int32_t>(std::min<int64_t>(Rows, p.rows - row_start));
    constexpr bool kDecode =
        KTile == 512 && KBlocks == 4 && WeightFeatures == 128;
    constexpr int32_t kQueryQuantum = kDecode ? 1 : 32;
    const int32_t local_rows =
        ((valid_rows + kQueryQuantum - 1) / kQueryQuantum) * kQueryQuantum;
    auto* projected = projected_storage;
    if constexpr (kDecode) {
      // Before streaming weights, the two weight stages hold one complete
      // input tile. Pack all four WRAM atoms from a single NRAM copy.
      constexpr int32_t kHidden = KTile * KBlocks;
      static_assert(Rows * kHidden <= 2 * WeightFeatures * KTile);
      copy_rows_gdram(
          matrix_input, p.input, row_start, kHidden, valid_rows, GDRAM2NRAM);
      __sync();
      for (int32_t block = 0; block < KBlocks; ++block) {
        __bang_load_matrix_async(resident_query + block * stage_elements,
                                 matrix_input + block * KTile,
                                 NRAM2WRAM,
                                 local_rows,
                                 KTile,
                                 kHidden * sizeof(bfloat16_t));
      }
      __sync();
    } else {
      __bang_write_value(
          matrix_input, Rows * KTile, static_cast<bfloat16_t>(0.0f));
      __sync();
      for (int32_t block = 0; block < blocks; ++block) {
        __memcpy_async(matrix_input,
                       static_cast<const bfloat16_t*>(p.input.data) +
                           row_start * p.input.stride[0] +
                           int64_t{block} * KTile,
                       KTile * sizeof(bfloat16_t),
                       GDRAM2NRAM,
                       KTile * sizeof(bfloat16_t),
                       p.input.stride[0] * sizeof(bfloat16_t),
                       valid_rows - 1);
        __sync();
        __bang_load_matrix_async(resident_query + block * stage_elements,
                                 matrix_input,
                                 NRAM2WRAM,
                                 local_rows,
                                 KTile,
                                 KTile * sizeof(bfloat16_t));
        __sync();
      }
    }
    constexpr int64_t kWeightStageElements = int64_t{WeightFeatures} * KTile;
    const int32_t feature_tiles =
        (head.width + WeightFeatures - 1) / WeightFeatures;
    const int32_t steps = blocks * feature_tiles;
    __memcpy_async(matrix_input,
                   static_cast<const bfloat16_t*>(weight.data) +
                       head.column * weight.stride[0],
                   KTile * sizeof(bfloat16_t),
                   GDRAM2NRAM,
                   KTile * sizeof(bfloat16_t),
                   weight.stride[0] * sizeof(bfloat16_t),
                   std::min(head.width, WeightFeatures) - 1);
    if constexpr (!kDecode) {
      __sync();
    }
    for (int32_t step = 0; step < steps; ++step) {
      if constexpr (kDecode) {
        // The incoming stage must be visible to SIMD. The previous SIMD
        // consumer must retire before IO reuses that weight buffer.
        sync_io_to_simd();
        if (step > 0) {
          sync_simd_to_io();
        }
      }
      const int32_t block = step / feature_tiles;
      const int32_t feature_start = (step % feature_tiles) * WeightFeatures;
      const int32_t features =
          std::min(WeightFeatures, head.width - feature_start);
      const auto* weight_tile =
          matrix_input + (step & 1) * kWeightStageElements;
      const auto* filters = resident_query + block * stage_elements;
      auto* feature_accum = accum + feature_start * local_rows;
      if (block == 0) {
        __bang_conv(feature_accum,
                    weight_tile,
                    filters,
                    KTile,
                    features,
                    1,
                    1,
                    1,
                    1,
                    1,
                    local_rows);
      } else {
        __bang_conv_partial(feature_accum,
                            weight_tile,
                            filters,
                            feature_accum,
                            KTile,
                            features,
                            1,
                            1,
                            1,
                            1,
                            1,
                            local_rows);
      }
      if (step + 1 < steps) {
        const int32_t next_block = (step + 1) / feature_tiles;
        const int32_t next_feature =
            ((step + 1) % feature_tiles) * WeightFeatures;
        auto* next_weight =
            matrix_input + ((step + 1) & 1) * kWeightStageElements;
        __memcpy_async(next_weight,
                       static_cast<const bfloat16_t*>(weight.data) +
                           (head.column + next_feature) * weight.stride[0] +
                           int64_t{next_block} * KTile,
                       KTile * sizeof(bfloat16_t),
                       GDRAM2NRAM,
                       KTile * sizeof(bfloat16_t),
                       weight.stride[0] * sizeof(bfloat16_t),
                       std::min(WeightFeatures, head.width - next_feature) - 1);
      }
      if constexpr (!kDecode) {
        __sync();
      }
    }
    if constexpr (kDecode) {
      __sync();
    }
    __bang_float2bfloat16(projected, accum, local_rows * head.width);
    if (kDecode && FuseIndexQuery && head.role == 2) {
      prepare_iq<2048>(p,
                       projected,
                       matrix_input,
                       gamma,
                       rope_scratch,
                       valid_rows,
                       local_rows,
                       row_start);
    } else if (head.role <= 1 || (head.role == 2 && p.prepare_index_query)) {
      const float* weights = head.role == 0
                                 ? p.q_gamma
                                 : (head.role == 1 ? p.k_gamma : p.iq_gamma);
      __memcpy(gamma, weights, head.width * sizeof(float), GDRAM2NRAM);
      __bang_bfloat162float(normed, projected, local_rows * head.width);
      __bang_mul(accum, normed, normed, local_rows * head.width);
      __bang_sumpool(
          reduction, accum, local_rows, 1, head.width, 1, head.width, 1, 1);
      __bang_mul_scalar(reduction, reduction, 1.0f / head.width, local_rows);
      __bang_add_scalar(reduction, reduction, p.eps, local_rows);
      __bang_rsqrt(reduction, reduction, local_rows);
      __bang_cycle_mul(
          normed, normed, reduction, local_rows * head.width, local_rows);
      __bang_transpose(accum, normed, head.width, local_rows);
      __bang_cycle_mul(
          accum, accum, gamma, local_rows * head.width, head.width);
      __bang_float2bfloat16(projected, accum, local_rows * head.width);
      auto* rope_input = reinterpret_cast<bfloat16_t*>(accum);
      auto* signs = reinterpret_cast<bfloat16_t*>(gamma);
      const int32_t rotary_half = p.rotary_dim / 2;
      const int32_t rope_bytes = p.rotary_dim * sizeof(bfloat16_t);
      const int32_t row_bytes = head.width * sizeof(bfloat16_t);
      if (valid_rows < local_rows) {
        __bang_write_value(
            cosine, local_rows * p.rotary_dim, static_cast<bfloat16_t>(0.0f));
        __bang_write_value(
            sine, local_rows * p.rotary_dim, static_cast<bfloat16_t>(0.0f));
      }
      __sync();
      __memcpy_async(rope_input,
                     projected,
                     rope_bytes,
                     NRAM2NRAM,
                     rope_bytes,
                     row_bytes,
                     local_rows - 1);
      __memcpy_async(rotated,
                     projected + rotary_half,
                     rope_bytes / 2,
                     NRAM2NRAM,
                     rope_bytes,
                     row_bytes,
                     local_rows - 1);
      __memcpy_async(rotated + rotary_half,
                     projected,
                     rope_bytes / 2,
                     NRAM2NRAM,
                     rope_bytes,
                     row_bytes,
                     local_rows - 1);
      __memcpy_async(cosine,
                     static_cast<const bfloat16_t*>(p.cosine.data) +
                         row_start * p.cosine.stride[0],
                     rope_bytes,
                     GDRAM2NRAM,
                     rope_bytes,
                     p.cosine.stride[0] * sizeof(bfloat16_t),
                     valid_rows - 1);
      __memcpy_async(sine,
                     static_cast<const bfloat16_t*>(p.sine.data) +
                         row_start * p.sine.stride[0],
                     rope_bytes,
                     GDRAM2NRAM,
                     rope_bytes,
                     p.sine.stride[0] * sizeof(bfloat16_t),
                     valid_rows - 1);
      __bang_write_value(signs, rotary_half, static_cast<bfloat16_t>(-1.0f));
      __bang_write_value(
          signs + rotary_half, rotary_half, static_cast<bfloat16_t>(1.0f));
      __sync();
      __bang_cycle_mul(
          rotated, rotated, signs, local_rows * p.rotary_dim, p.rotary_dim);
      apply_rope_final_bf16(rope_input,
                            rope_input,
                            rotated,
                            cosine,
                            sine,
                            rope_scratch,
                            local_rows * p.rotary_dim);
      __sync();
      __memcpy_async(projected,
                     rope_input,
                     rope_bytes,
                     NRAM2NRAM,
                     row_bytes,
                     rope_bytes,
                     local_rows - 1);
      // Wait for the NRAM-to-NRAM RoPE prefix before Q stores to GDRAM.
      if constexpr (kDecode) {
        sync_mv_to_io();
      }
    } else {
      auto* row_major = reinterpret_cast<bfloat16_t*>(normed);
      __bang_transpose(row_major, projected, head.width, local_rows);
      projected = row_major;
    }
    store_slice_output<Rows>(p,
                             head,
                             0,
                             head.width,
                             head.role == 3,
                             false,
                             row_start,
                             valid_rows,
                             projected,
                             cosine,
                             sine,
                             rotated,
                             cached_slots,
                             scatter_offsets,
                             scatter_mask);
    __sync();
  }
}
