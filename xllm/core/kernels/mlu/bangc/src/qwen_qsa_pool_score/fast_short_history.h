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

// Ultra-compact, 32-core Union1 dynamic-cluster, tail-biased, TRUE 3-way
// concurrent (IO || MV || SIMD) double-buffered async-pipelined fast-path
// kernel for Qwen3.8-Flash-Next Decode / MTP short-history pool scoring.
// Key design features:
//   1. cnrtFuncTypeUnion1 with dynamic cluster sizing ({4, clusters, 1}).
//   2. SingleRow specialization (p.max_queries == 1): eliminates
//   packed_queries,
//      results buffer, multi-row loops & strided stores, shrinking NRAM &
//      I-cache footprint and unlocking SubTile=320 (exact 2x320 for 640g B=4)
//      and SubTile=512 (exact 5x512 for 2560g B=16).
//   3. Overlapped gather-offset pre-build: builds chunk 0 offsets -> launches
//      Gather(0) IMMEDIATELY -> builds remaining slice offsets on SIMD while
//      Gather(0) is in flight -> ZERO offset gen & ZERO SIMD->IO sync inside
//      the hot loop.
//   4. True 3-way concurrent pipeline (IO Gather(c+1) || MV Move(c) ||
//      SIMD Compute(c-1)) using explicit cross-iteration syncs.
//   5. Balanced dual-channel IO0+IO1 commit tail: splits large cur_old across
//      IO0+IO1 first, then overlaps final 32 old groups (IO0) with fresh-pool
//      prep + commit (IO1+SIMD).

namespace fast_short {

static constexpr int32_t kDim = 128;
static constexpr int32_t kHeads = 4;
static constexpr int32_t kPoolSize = 4;
static constexpr int32_t kPageSize = 16;
static constexpr int32_t kGroupsPerPage = 4;
static constexpr int32_t kRotaryDim = 64;
static constexpr int32_t kMaxQueryRows = 16;
static constexpr int32_t kMaxQueryCols = kMaxQueryRows * kHeads;  // 64
static constexpr int32_t kMaxCachedPages = 2048;
static constexpr int32_t kPrefetchGroups = 4608;
static constexpr int32_t kPrefetchPages = kPrefetchGroups / kGroupsPerPage;
static constexpr int32_t kDecodeCores = 32;
static constexpr int32_t kDescBatchPages = 256;
static constexpr int32_t kCoalesceOutFloatsSingle = 12288;  // 48 KB NRAM
static constexpr int32_t kCoalesceOutFloatsMulti = 20480;   // 80 KB NRAM

// Read an int64 scalar from NRAM using ONLY 32-bit NRAM scalar loads
// (avoids cncc 64-bit NRAM scalar load stalls).
__mlu_func__ int64_t load_nram_i64(const void* base, uint32_t idx) {
  const auto* u32 = static_cast<const uint32_t*>(base);
  const uint32_t lo = u32[2u * idx];
  const int32_t hi = static_cast<int32_t>(u32[2u * idx + 1u]);
  return (static_cast<int64_t>(hi) << 32) | static_cast<int64_t>(lo);
}

// Decode a page ID from NRAM page_id_cache using ONLY 32-bit NRAM scalar loads
// (avoids cncc 64-bit NRAM scalar load stalls).
template <bool TableInt64>
__mlu_func__ int64_t cached_page_id(const uint8_t* page_id_cache,
                                    int32_t local_page) {
  if constexpr (TableInt64) {
    const auto* u32 = reinterpret_cast<const uint32_t*>(page_id_cache);
    const uint32_t lo = u32[2 * local_page];
    const int32_t hi = static_cast<int32_t>(u32[2 * local_page + 1]);
    return std::max<int64_t>(
        0, (static_cast<int64_t>(hi) << 32) | static_cast<int64_t>(lo));
  } else {
    return std::max<int64_t>(
        0,
        static_cast<int64_t>(
            reinterpret_cast<const int32_t*>(page_id_cache)[local_page]));
  }
}

// Compact fresh-pool preparation using IO1 + SIMD exclusively so IO0 can
// concurrently gather historical summaries. Marked noinline so pure-history
// cores never fetch its I-cache lines.
template <bool TableInt64>
__attribute__((noinline)) __mlu_func__ void prepare_fresh_range_io1(
    bfloat16_t* dst_rows,
    uint8_t* scratch,
    const uint8_t* page_id_cache,
    int64_t slice_page_begin,
    float* gamma,
    bool* gamma_ready,
    const PoolScoreParams* p_ptr,
    int64_t fresh_start,
    int32_t fresh_count,
    int64_t commit_begin,
    int64_t complete_end) {
  const PoolScoreParams& p = *p_ptr;
  auto* raw_bf = reinterpret_cast<bfloat16_t*>(scratch);          // 1024 B
  auto* rope_bf = reinterpret_cast<bfloat16_t*>(scratch + 1024);  // 256 B
  auto* tmp_f32 = reinterpret_cast<float*>(scratch + 1280);       // 512 B
  auto* sq_f32 = reinterpret_cast<float*>(scratch + 1792);        // 512 B
  auto* work0 = reinterpret_cast<float*>(scratch + 2304);         // 256 B
  auto* work1 = reinterpret_cast<float*>(scratch + 2560);         // 256 B

  if (!*gamma_ready) {
    __memcpy_io1_async(gamma, p.norm_weight, kDim * sizeof(float), GDRAM2NRAM);
  }
  const uint32_t tok_stride_bytes =
      static_cast<uint32_t>(p.cache.stride[2] * sizeof(bfloat16_t));
  for (int32_t g = 0; g < fresh_count; ++g) {
    if (g > 0) {
      asm volatile("sync.psimd.cio1;\n\t" ::: "memory");
    }
    const int64_t grp = fresh_start + g;
    const int64_t logical0 = grp << 2;
    const int32_t local_page =
        static_cast<int32_t>((grp >> 2) - slice_page_begin);
    const int64_t page = cached_page_id<TableInt64>(page_id_cache, local_page);
    const int32_t within = static_cast<int32_t>(logical0 & 15);
    const int64_t base = page * p.cache.stride[0] + within * p.cache.stride[2];
    const auto* src_ptr = static_cast<const bfloat16_t*>(p.cache.data) + base;

    __memcpy_io1_async(raw_bf,
                       src_ptr,
                       kDim * sizeof(bfloat16_t),
                       GDRAM2NRAM,
                       kDim * sizeof(bfloat16_t),
                       tok_stride_bytes,
                       3);
    __memcpy_io1_async(
        rope_bf, src_ptr + kDim, kDim * sizeof(bfloat16_t), GDRAM2NRAM);
    asm volatile("sync.pio1.csimd;\n\t" ::: "memory");
    if (!*gamma_ready) {
      __bang_add_scalar(gamma, gamma, 1.0f, kDim);
      *gamma_ready = true;
    }

    asm volatile(
        "pool.sum.nram.precvt.f32.bf16 [%[dst]], [%[src]], 128, 1, 4, "
        "1, 4, 4, 1;\n\t"
        :
        : [dst] "r"(tmp_f32), [src] "r"(raw_bf)
        : "memory");
    __bang_mul_scalar(tmp_f32, tmp_f32, 0.25f, kDim);
    bfloat16_t* dst_row = dst_rows + g * kDim;
    __bang_float2bfloat16_rn(dst_row, tmp_f32, kDim);
    __bang_bfloat162float(tmp_f32, dst_row, kDim);

    __bang_mul(sq_f32, tmp_f32, tmp_f32, kDim);
    const float sum_sq = __bang_sum(sq_f32, kDim);
    const float inv_rms = 1.0f / sqrtf(sum_sq * (1.0f / 128.0f) + p.eps);
    __bang_mul_scalar(tmp_f32, tmp_f32, inv_rms, kDim);
    __bang_mul(tmp_f32, tmp_f32, gamma, kDim);
    __bang_float2bfloat16_rn(dst_row, tmp_f32, kDim);

    const bfloat16_t* cos_bf = rope_bf;
    const bfloat16_t* sin_bf = rope_bf + kRotaryDim;
    asm volatile("mult.nram.f32.bf16 [%[dst]], [%[x]], [%[c]], 64;\n\t"
                 :
                 : [dst] "r"(work0), [x] "r"(dst_row), [c] "r"(cos_bf)
                 : "memory");
    asm volatile("mult.nram.f32.bf16 [%[dst]], [%[x]], [%[s]], 32;\n\t"
                 :
                 : [dst] "r"(work1), [x] "r"(dst_row + 32), [s] "r"(sin_bf)
                 : "memory");
    asm volatile("mult.nram.f32.bf16 [%[dst]], [%[x]], [%[s]], 32;\n\t"
                 :
                 : [dst] "r"(work1 + 32), [x] "r"(dst_row), [s] "r"(sin_bf + 32)
                 : "memory");
    __bang_sub(work0, work0, work1, 32);
    __bang_add(work0 + 32, work0 + 32, work1 + 32, 32);
    __bang_float2bfloat16_rn(dst_row, work0, kRotaryDim);

    if (p.commit_summaries && grp >= commit_begin && grp < complete_end) {
      asm volatile("sync.psimd.cio1;\n\t" ::: "memory");
      auto* commit_dst = static_cast<bfloat16_t*>(p.cache.data) + base +
                         3 * p.cache.stride[2] + kDim;
      __memcpy_io1_async(
          commit_dst, dst_row, kDim * sizeof(bfloat16_t), NRAM2GDRAM);
    }
  }
}

// Page-batched, dual-channel (IO0+IO1), NRAM-cached-page-ID vectorized
// fresh-pool preparation (32 pools/batch) for commit bursts (fresh_count > 4).
// Uses pooled_bf1 (64 KiB) as temporary workspace and issues 1 strided DMA per
// page run (up to 4 pools / 16 tokens per DMA) with zero GDRAM table reads.
template <bool TableInt64>
__attribute__((noinline)) __mlu_func__ void prepare_fresh_range_batched(
    bfloat16_t* dst_rows,
    bfloat16_t* batch_buf_64k,
    uint8_t* fresh_scratch,
    const uint8_t* page_id_cache,
    int64_t slice_page_begin,
    float* gamma,
    bool* gamma_ready,
    const PoolScoreParams* p_ptr,
    int64_t fresh_start,
    int32_t fresh_count,
    int64_t commit_begin,
    int64_t complete_end) {
  constexpr int32_t kBatch = 32;
  constexpr int32_t kBatchElems = kBatch * kDim;
  const PoolScoreParams& p = *p_ptr;

  auto* buf_bytes = reinterpret_cast<uint8_t*>(batch_buf_64k);
  // Phase 1 layout (no overlap with rope_bf at [56 KiB, 64 KiB)):
  //   raw_bf   : [0, 32 KiB)  -> [32, 4, 128] bf16
  //   tmp_f32_p1: [32, 48 KiB) -> [32, 128] fp32
  //   rope_bf  : [56, 64 KiB) -> [32, 128] bf16 ([cos(64), sin(64)])
  // Phase 2 layout (after pool.sum + bf16_rn into bf_tmp):
  //   bf_tmp   : [0, 8 KiB)   -> [32, 128] bf16
  //   tmp_f32  : [8, 24 KiB)  -> [32, 128] fp32
  //   trans_f32: [24, 40 KiB) -> [128, 32] fp32
  //   sq_f32   : [40, 56 KiB) -> [128, 32] fp32
  //   rope_bf  : [56, 64 KiB) -> [32, 128] bf16
  auto* raw_bf = reinterpret_cast<bfloat16_t*>(buf_bytes);
  auto* bf_tmp = reinterpret_cast<bfloat16_t*>(buf_bytes);
  auto* tmp_f32_p1 = reinterpret_cast<float*>(buf_bytes + 32768);
  auto* tmp_f32 = reinterpret_cast<float*>(buf_bytes + 8192);
  auto* trans_f32 = reinterpret_cast<float*>(buf_bytes + 24576);
  auto* sq_f32 = reinterpret_cast<float*>(buf_bytes + 40960);
  auto* rope_bf = reinterpret_cast<bfloat16_t*>(buf_bytes + 57344);

  auto* rms_f32 = reinterpret_cast<float*>(fresh_scratch);             // 128 B
  auto* sign_bits = reinterpret_cast<uint16_t*>(fresh_scratch + 256);  // 128 B
  auto* run_base = reinterpret_cast<int64_t*>(fresh_scratch + 1024);   // 128 B
  auto* run_g0 = reinterpret_cast<int32_t*>(fresh_scratch + 1152);     // 64 B
  auto* run_len = reinterpret_cast<int32_t*>(fresh_scratch + 1216);    // 64 B

  // Vectorized RoPE views inside dead [8 KiB, 40 KiB) region of batch_buf_64k:
  //   bf_tmp    : [0, 8 KiB)   -> [32, 128] bf16
  //   compact_bf: [8, 12 KiB)  -> [32, 64] bf16
  //   rotated_bf: [12, 16 KiB) -> [32, 64] bf16
  //   cos_bf    : [16, 20 KiB) -> [32, 64] bf16
  //   sin_bf    : [20, 24 KiB) -> [32, 64] bf16
  //   rope_w0   : [24, 32 KiB) -> [32, 64] fp32
  //   rope_w1   : [32, 40 KiB) -> [32, 64] fp32
  //   rope_bf   : [56, 64 KiB) -> [32, 128] bf16 ([cos(64), sin(64)])
  auto* compact_bf = reinterpret_cast<bfloat16_t*>(buf_bytes + 8192);
  auto* rotated_bf = reinterpret_cast<bfloat16_t*>(buf_bytes + 12288);
  auto* cos_bf = reinterpret_cast<bfloat16_t*>(buf_bytes + 16384);
  auto* sin_bf = reinterpret_cast<bfloat16_t*>(buf_bytes + 20480);
  auto* rope_w0 = reinterpret_cast<float*>(buf_bytes + 24576);
  auto* rope_w1 = reinterpret_cast<float*>(buf_bytes + 32768);

  constexpr int32_t kRotaryHalf = kRotaryDim / 2;
  constexpr uint16_t kBf16SignBit = 0x8000u;
  __bang_write_value(sign_bits, kRotaryDim, static_cast<uint16_t>(0));
  __bang_write_value(sign_bits, kRotaryHalf, kBf16SignBit);

  if (!*gamma_ready) {
    __memcpy_io1_async(gamma, p.norm_weight, kDim * sizeof(float), GDRAM2NRAM);
  }
  const uint32_t tok_stride_bytes =
      static_cast<uint32_t>(p.cache.stride[2] * sizeof(bfloat16_t));
  const uint32_t group_stride_bytes = 4u * tok_stride_bytes;

  for (int32_t g0 = 0; g0 < fresh_count; g0 += kBatch) {
    const int32_t cur_b = std::min(kBatch, fresh_count - g0);
    int32_t num_runs = 0;
    for (int32_t g = 0; g < cur_b;) {
      const int64_t grp = fresh_start + g0 + g;
      const int32_t in_page_grp = static_cast<int32_t>(grp & 3);
      const int32_t run = std::min(cur_b - g, 4 - in_page_grp);
      const int32_t local_page =
          static_cast<int32_t>((grp >> 2) - slice_page_begin);
      const int64_t page =
          cached_page_id<TableInt64>(page_id_cache, local_page);
      const int64_t base =
          page * p.cache.stride[0] + (in_page_grp << 2) * p.cache.stride[2];
      run_base[num_runs] = base;
      run_g0[num_runs] = g;
      run_len[num_runs] = run;
      const auto* src_ptr = static_cast<const bfloat16_t*>(p.cache.data) + base;
      const int32_t tok_rows = run << 2;
      if ((num_runs & 1) == 0) {
        __memcpy_io0_async(raw_bf + g * (4 * kDim),
                           src_ptr,
                           kDim * sizeof(bfloat16_t),
                           GDRAM2NRAM,
                           kDim * sizeof(bfloat16_t),
                           tok_stride_bytes,
                           tok_rows - 1);
        if (run == 1) {
          __memcpy_io0_async(rope_bf + g * kDim,
                             src_ptr + kDim,
                             kDim * sizeof(bfloat16_t),
                             GDRAM2NRAM);
        } else {
          __memcpy_io0_async(rope_bf + g * kDim,
                             src_ptr + kDim,
                             kDim * sizeof(bfloat16_t),
                             GDRAM2NRAM,
                             kDim * sizeof(bfloat16_t),
                             group_stride_bytes,
                             run - 1);
        }
      } else {
        __memcpy_io1_async(raw_bf + g * (4 * kDim),
                           src_ptr,
                           kDim * sizeof(bfloat16_t),
                           GDRAM2NRAM,
                           kDim * sizeof(bfloat16_t),
                           tok_stride_bytes,
                           tok_rows - 1);
        if (run == 1) {
          __memcpy_io1_async(rope_bf + g * kDim,
                             src_ptr + kDim,
                             kDim * sizeof(bfloat16_t),
                             GDRAM2NRAM);
        } else {
          __memcpy_io1_async(rope_bf + g * kDim,
                             src_ptr + kDim,
                             kDim * sizeof(bfloat16_t),
                             GDRAM2NRAM,
                             kDim * sizeof(bfloat16_t),
                             group_stride_bytes,
                             run - 1);
        }
      }
      ++num_runs;
      g += run;
    }
    asm volatile("sync.pio0.pio1.csimd;\n\t" ::: "memory");
    if (!*gamma_ready) {
      __bang_add_scalar(gamma, gamma, 1.0f, kDim);
      *gamma_ready = true;
    }
    if (cur_b < kBatch) {
      __bang_write_value(raw_bf + cur_b * (4 * kDim),
                         (kBatch - cur_b) * (4 * kDim),
                         static_cast<bfloat16_t>(0));
    }

    // Vectorized 4-token mean across all 32 pools in one instruction.
    asm volatile(
        "pool.sum.nram.precvt.f32.bf16 [%[dst]], [%[src]], 128, 32, 4, "
        "1, 4, 1, 1;\n\t"
        :
        : [dst] "r"(tmp_f32_p1), [src] "r"(raw_bf)
        : "memory");
    __bang_mul_scalar(tmp_f32_p1, tmp_f32_p1, 0.25f, kBatchElems);
    __bang_float2bfloat16_rn(bf_tmp, tmp_f32_p1, kBatchElems);
    __bang_bfloat162float(tmp_f32, bf_tmp, kBatchElems);

    // Vectorized RMSNorm across all 32 pools (zero scalar __bang_sum stalls).
    __bang_transpose(trans_f32, tmp_f32, kBatch, kDim);
    __bang_mul(sq_f32, trans_f32, trans_f32, kBatchElems);
    __bang_sumpool(rms_f32, sq_f32, kBatch, 1, kDim, 1, kDim, kDim, 1);
    __bang_mul_scalar(rms_f32, rms_f32, 1.0f / 128.0f, kBatch);
    __bang_add_scalar(rms_f32, rms_f32, p.eps, kBatch);
    __bang_rsqrt(rms_f32, rms_f32, kBatch);
    __bang_cycle_mul(trans_f32, trans_f32, rms_f32, kBatchElems, kBatch);
    __bang_transpose(tmp_f32, trans_f32, kDim, kBatch);
    __bang_cycle_mul(tmp_f32, tmp_f32, gamma, kBatchElems, kDim);
    __bang_float2bfloat16_rn(bf_tmp, tmp_f32, kBatchElems);

    // Vectorized RoPE across all cur_b pools in 5 SIMD ops (vs 192 serial ops).
    asm volatile("sync.psimd.cmv;\n\t" ::: "memory");
    const uint32_t rot_bytes = kRotaryDim * sizeof(bfloat16_t);
    const uint32_t half_bytes = kRotaryHalf * sizeof(bfloat16_t);
    const uint32_t dim_bytes = kDim * sizeof(bfloat16_t);
    const uint32_t mv_seg = static_cast<uint32_t>(cur_b - 1);
    __memcpy_async(
        compact_bf, bf_tmp, rot_bytes, NRAM2NRAM, rot_bytes, dim_bytes, mv_seg);
    __memcpy_async(rotated_bf,
                   bf_tmp + kRotaryHalf,
                   half_bytes,
                   NRAM2NRAM,
                   rot_bytes,
                   dim_bytes,
                   mv_seg);
    __memcpy_async(rotated_bf + kRotaryHalf,
                   bf_tmp,
                   half_bytes,
                   NRAM2NRAM,
                   rot_bytes,
                   dim_bytes,
                   mv_seg);
    __memcpy_async(
        cos_bf, rope_bf, rot_bytes, NRAM2NRAM, rot_bytes, dim_bytes, mv_seg);
    __memcpy_async(sin_bf,
                   rope_bf + kRotaryDim,
                   rot_bytes,
                   NRAM2NRAM,
                   rot_bytes,
                   dim_bytes,
                   mv_seg);
    asm volatile("sync.pmv.csimd;\n\t" ::: "memory");
    const int32_t rot_elems = cur_b * kRotaryDim;
    __bang_cycle_bxor(reinterpret_cast<uint16_t*>(rotated_bf),
                      reinterpret_cast<uint16_t*>(rotated_bf),
                      sign_bits,
                      rot_elems,
                      kRotaryDim);
    asm volatile("mult.nram.f32.bf16 [%[dst]], [%[x]], [%[c]], %[n];\n\t"
                 :
                 : [dst] "r"(rope_w0),
                   [x] "r"(compact_bf),
                   [c] "r"(cos_bf),
                   [n] "r"(rot_elems)
                 : "memory");
    asm volatile("mult.nram.f32.bf16 [%[dst]], [%[x]], [%[s]], %[n];\n\t"
                 :
                 : [dst] "r"(rope_w1),
                   [x] "r"(rotated_bf),
                   [s] "r"(sin_bf),
                   [n] "r"(rot_elems)
                 : "memory");
    __bang_add(rope_w0, rope_w0, rope_w1, rot_elems);
    __bang_float2bfloat16_rn(compact_bf, rope_w0, rot_elems);

    // Write rotary prefix (from compact_bf) and non-rotary suffix (from bf_tmp)
    // directly into disjoint halves of dst_rows (pooled_bf0) with zero MV RAW
    // hazard so commit stores read from dst_rows while batch_buf_64k is freed.
    asm volatile("sync.psimd.cmv;\n\t" ::: "memory");
    __memcpy_async(dst_rows + g0 * kDim,
                   compact_bf,
                   rot_bytes,
                   NRAM2NRAM,
                   dim_bytes,
                   rot_bytes,
                   mv_seg);
    __memcpy_async(dst_rows + g0 * kDim + kRotaryDim,
                   bf_tmp + kRotaryDim,
                   rot_bytes,
                   NRAM2NRAM,
                   dim_bytes,
                   dim_bytes,
                   mv_seg);
    asm volatile("sync.pmv.cio0.cio1;\n\t" ::: "memory");
    if (p.commit_summaries) {
      for (int32_t r = 0; r < num_runs; ++r) {
        const int32_t g = run_g0[r];
        const int32_t len = run_len[r];
        const int64_t r_start = fresh_start + g0 + g;
        const int64_t c_lo = std::max(r_start, commit_begin);
        const int64_t c_hi = std::min(r_start + len, complete_end);
        if (c_lo < c_hi) {
          const int32_t off_g = static_cast<int32_t>(c_lo - r_start);
          const int32_t c_len = static_cast<int32_t>(c_hi - c_lo);
          auto* commit_dst = static_cast<bfloat16_t*>(p.cache.data) +
                             run_base[r] + (off_g * 4 + 3) * p.cache.stride[2] +
                             kDim;
          const bfloat16_t* commit_src = dst_rows + (g0 + g + off_g) * kDim;
          if ((r & 1) == 0) {
            if (c_len == 1) {
              __memcpy_io0_async(commit_dst,
                                 commit_src,
                                 kDim * sizeof(bfloat16_t),
                                 NRAM2GDRAM);
            } else {
              __memcpy_io0_async(commit_dst,
                                 commit_src,
                                 kDim * sizeof(bfloat16_t),
                                 NRAM2GDRAM,
                                 group_stride_bytes,
                                 kDim * sizeof(bfloat16_t),
                                 c_len - 1);
            }
          } else {
            if (c_len == 1) {
              __memcpy_io1_async(commit_dst,
                                 commit_src,
                                 kDim * sizeof(bfloat16_t),
                                 NRAM2GDRAM);
            } else {
              __memcpy_io1_async(commit_dst,
                                 commit_src,
                                 kDim * sizeof(bfloat16_t),
                                 NRAM2GDRAM,
                                 group_stride_bytes,
                                 kDim * sizeof(bfloat16_t),
                                 c_len - 1);
            }
          }
        }
      }
    }
  }
  asm volatile("sync.pio0.pio1.pmv.csimd.cmv.cio0.cio1;\n\t" ::: "memory");
}

// Build uint32 gather byte offsets purely on SIMD (zero Move ops, zero syncs).
template <bool TableInt64>
__mlu_func__ void build_gather_offsets_u32(uint32_t* offsets32,
                                           uint32_t* tmp_buf,
                                           const void* page_ids_ptr,
                                           int32_t pages,
                                           uint32_t page_bytes,
                                           uint32_t off0,
                                           uint32_t off1,
                                           uint32_t off2,
                                           uint32_t off3) {
  uint32_t* bases32 = tmp_buf;
  uint32_t* tmp4 = tmp_buf + ((pages + 31) & ~31);
  if constexpr (!TableInt64) {
    const auto* ids32 = static_cast<const int32_t*>(page_ids_ptr);
    __bang_relu(reinterpret_cast<int32_t*>(bases32), ids32, pages);
    __bang_mul_scalar(bases32, bases32, page_bytes, pages);
  } else {
    const auto* ids_as_i32 = static_cast<const int32_t*>(page_ids_ptr);
    auto* deint = reinterpret_cast<int32_t*>(tmp4);
    __bang_transpose(deint, ids_as_i32, pages, 2);
    auto* lo = reinterpret_cast<uint32_t*>(deint);
    auto* hi = deint + pages;
    auto* mask = reinterpret_cast<int32_t*>(bases32);
    __bang_ge_scalar(mask, hi, int32_t{0}, pages);
    __bang_mul(bases32, lo, reinterpret_cast<uint32_t*>(mask), pages);
    __bang_mul_scalar(bases32, bases32, page_bytes, pages);
  }
  __bang_add_scalar(tmp4, bases32, off0, pages);
  __bang_add_scalar(tmp4 + pages, bases32, off1, pages);
  __bang_add_scalar(tmp4 + 2 * pages, bases32, off2, pages);
  __bang_add_scalar(tmp4 + 3 * pages, bases32, off3, pages);
  __bang_transpose(offsets32, tmp4, 4, pages);
}

__mlu_func__ void issue_dual_gather(bfloat16_t* dst,
                                    const void* cache_data,
                                    const uint32_t* offsets,
                                    int32_t count) {
  if (count >= 16) {
    const int32_t half_count = count >> 1;
    __gather_io0_async(dst,
                       cache_data,
                       offsets,
                       kDim * sizeof(bfloat16_t),
                       GDRAM2NRAM,
                       kDim * sizeof(bfloat16_t),
                       half_count);
    __gather_io1_async(dst + half_count * kDim,
                       cache_data,
                       offsets + half_count,
                       kDim * sizeof(bfloat16_t),
                       GDRAM2NRAM,
                       kDim * sizeof(bfloat16_t),
                       count - half_count);
  } else {
    __gather_io0_async(dst,
                       cache_data,
                       offsets,
                       kDim * sizeof(bfloat16_t),
                       GDRAM2NRAM,
                       kDim * sizeof(bfloat16_t),
                       count);
  }
}

// Cold-path 2-zone weighted page partitioner for multi-page commit bursts
// (commit_groups >= 5 spanning >= 2 pages). Marked noinline so normal
// Decode/MTP (0-4 commit groups) never fetches its I-cache lines.
__attribute__((noinline)) __mlu_func__ uint64_t
compute_slice_pages_burst(uint32_t total_pages,
                          uint32_t slices,
                          uint32_t slice,
                          int64_t commit_begin,
                          int64_t complete_end) {
  auto pack = [](uint32_t b, uint32_t e) -> uint64_t {
    return (static_cast<uint64_t>(e) << 32) | static_cast<uint64_t>(b);
  };
  const int64_t cap = static_cast<int64_t>(total_pages) << 2;
  const uint32_t c_lo = static_cast<uint32_t>(
      std::min<int64_t>(cap, std::max<int64_t>(0, commit_begin)));
  const uint32_t c_hi = static_cast<uint32_t>(
      std::min<int64_t>(cap, std::max<int64_t>(0, complete_end)));
  if (c_hi <= c_lo) {
    return pack(total_pages + 1u, total_pages + 1u);  // sentinel: use fast path
  }
  const uint32_t cp_begin = c_lo >> 2;
  const uint32_t cp_end = (c_hi + 3u) >> 2;
  const uint32_t commit_pages = cp_end - cp_begin;
  if (commit_pages < 2u) {
    return pack(total_pages + 1u, total_pages + 1u);
  }
  const uint32_t front_slices = slices - 1u;
  const uint32_t hist_pages = cp_begin;
  constexpr uint32_t kWeightPerPage = 56u;
  const uint32_t commit_work = 80u + 14u * (c_hi - c_lo);

  if (hist_pages > 0u && commit_work <= hist_pages / front_slices) {
    const uint32_t h_tail = (hist_pages - commit_work * front_slices) / slices;
    const uint32_t split_page = hist_pages - h_tail;
    if (slice == front_slices) {
      return pack(split_page, total_pages);
    }
    return pack((split_page * slice) / front_slices,
                (split_page * (slice + 1u)) / front_slices);
  }
  if (slices == 2u) {
    uint32_t extra_c = 0u;
    if (commit_pages > hist_pages / kWeightPerPage) {
      const uint32_t excess = commit_pages * kWeightPerPage - hist_pages;
      extra_c =
          std::min<uint32_t>(commit_pages - 1u, excess / (2u * kWeightPerPage));
    }
    const uint32_t split_page = cp_begin + extra_c;
    return (slice == 0u) ? pack(0u, split_page) : pack(split_page, total_pages);
  }
  uint32_t s_h = 0u;
  if (hist_pages > 0u) {
    const uint32_t denom = hist_pages + commit_work;
    s_h = (slices * hist_pages + (denom >> 1)) / denom;
    const uint32_t max_sh = std::min<uint32_t>(hist_pages, front_slices);
    const uint32_t min_sh =
        (slices > commit_pages) ? (slices - commit_pages) : 1u;
    s_h = std::min<uint32_t>(max_sh, std::max<uint32_t>(min_sh, s_h));
  }
  const uint32_t s_c = std::min<uint32_t>(slices - s_h, commit_pages);
  if (slice < s_h) {
    return pack((hist_pages * slice) / s_h, (hist_pages * (slice + 1u)) / s_h);
  }
  if (slice < s_h + s_c) {
    const uint32_t k = slice - s_h;
    const uint32_t b = cp_begin + (commit_pages * k) / s_c;
    const uint32_t e = (k + 1u == s_c)
                           ? total_pages
                           : (cp_begin + (commit_pages * (k + 1u)) / s_c);
    return pack(b, e);
  }
  return pack(total_pages, total_pages);
}

// Compute tail-biased, 4-page-aligned page range [page_begin, page_end) for
// slice s of S using ONLY unsigned 32-bit math (ZERO 64-bit signed div!).
template <int32_t SubTile, bool SingleRow>
__mlu_func__ void compute_slice_pages(uint32_t total_pages,
                                      uint32_t slices,
                                      uint32_t slice,
                                      int64_t commit_begin,
                                      int64_t complete_end,
                                      int64_t& page_begin,
                                      int64_t& page_end) {
  if (slices <= 1u) {
    page_begin = 0;
    page_end = total_pages;
    return;
  }
  if (__builtin_expect(complete_end > commit_begin + 4, 0)) {
    const uint64_t packed = compute_slice_pages_burst(
        total_pages, slices, slice, commit_begin, complete_end);
    const uint32_t pb = static_cast<uint32_t>(packed & 0xffffffffu);
    if (pb <= total_pages) {
      page_begin = pb;
      page_end = static_cast<uint32_t>(packed >> 32);
      return;
    }
  }
  const uint32_t ceil_pages = (total_pages + slices - 1u) / slices;
  uint32_t front_per_slice = ceil_pages;
  const uint32_t front_slices = slices - 1u;
  if (ceil_pages >= 16u) {
    const uint32_t aligned = (ceil_pages + 3u) & ~3u;
    if (aligned * front_slices < total_pages) {
      front_per_slice = aligned;
    }
    const uint32_t rem = total_pages - front_per_slice * front_slices;
    if (rem + 20u > front_per_slice && front_per_slice >= 64u) {
      const uint32_t extra_cap =
          (front_per_slice >= 500u ||
           (SingleRow && SubTile == 256 && front_per_slice >= 140u))
              ? 44u
              : 24u;
      const uint32_t extra = std::min<uint32_t>(extra_cap, rem >> 2);
      const uint32_t boost = (extra + front_slices - 1u) / front_slices;
      const uint32_t boosted = (front_per_slice + boost + 3u) & ~3u;
      if (boosted * front_slices < total_pages) {
        front_per_slice = boosted;
      }
    }
  }
  if (front_per_slice * front_slices >= total_pages) {
    page_begin = (total_pages * slice) / slices;
    page_end = (total_pages * (slice + 1u)) / slices;
    return;
  }
  const uint32_t front_total = front_per_slice * front_slices;
  if (slice == front_slices) {
    page_begin = front_total;
    page_end = total_pages;
  } else {
    page_begin = front_per_slice * slice;
    page_end = front_per_slice * (slice + 1u);
  }
}

// The score row lives in out_buf. Only reserve one 128-byte alignment unit
// for the standalone selector's resident-row field.
using DecodeSelectStorage = SelectStorage<32>;
static_assert(kDecodeIndexerMaxGroups <= kChunk);
static_assert(kDecodeIndexerMaxGroups <= kCoalesceOutFloatsSingle);

__mlu_func__ bool try_select_visible_pools(DecodeSelectStorage* sb,
                                           float* scores,
                                           int32_t* ids,
                                           int32_t pools,
                                           int32_t rows,
                                           int32_t visible) {
  constexpr int32_t kCount = kDecodeIndexerTopK;
  // The direct search operates on a single chunk, so append_selected
  // filters the int32 ID bits without applying a floating-point offset.
  // Use only complete pools, excluding a graph bucket's unused suffix.
  if ((rows != 8 && rows != 48 && rows != 96) || pools < 4096 || pools > 4608) {
    return false;
  }
  const int32_t live = std::min(pools, std::max(visible, 0) >> 2);
  if (live <= kCount) {
    return false;
  }
  const int32_t width = (live + 63) & ~63;
  __bang_incseq(reinterpret_cast<int32_t*>(sb->iota), width);
  if (width > pools) {
    __bang_write_value(scores + pools, width - pools, -INFINITY);
  }
  // Queue both extrema before reading the NaN/+inf count. Nonfinite scores
  // retain the original selector and padding.
  const int32_t height = width / 64;
  __bang_nan_maxpool(sb->compare + 64,
                     scores,
                     64,
                     height,
                     1,
                     height,
                     1,
                     1,
                     height,
                     1,
                     1,
                     1,
                     1);
  __bang_lt_scalar(sb->compare, sb->compare + 64, INFINITY, 64);
  __bang_argmax(sb->picked, sb->compare + 64, 64);
  __bang_argmin(sb->picked + 64, scores, live);
  const uint32_t finite = __bang_count(sb->compare, 64);
  const float range[2] = {__load_nram(sb->picked + 64),
                          __load_nram(sb->picked)};
  if (finite == 64 && range[0] >= -kMaxFinite) {
    const float probe = moment_probe(sb, scores, live, kCount);
    uint32_t count = 0;
    const float threshold = find_threshold_lean(
        sb, scores, width, kCount, live, range, probe, &count);
    append_selected(sb,
                    scores,
                    width,
                    threshold,
                    count,
                    kCount,
                    /*ids=*/nullptr,
                    /*id_base=*/0.0f,
                    /*values=*/false);
    __sync_compute();
    __memcpy(ids, sb->picked, kCount * sizeof(int32_t), NRAM2GDRAM);
    return true;
  }
  return false;
}

__mlu_func__ void emit_decode_ids(DecodeSelectStorage* sb,
                                  float* scores,
                                  int32_t* ids,
                                  int32_t pools,
                                  int32_t rows,
                                  SelectTuning& tuning) {
  constexpr int32_t kCount = kDecodeIndexerTopK;
  const int32_t padded = (pools + 63) & ~63;
  init_iota(sb, padded);
  if (padded > pools) {
    __bang_write_value(scores + pools, padded - pools, -INFINITY);
  }
  int32_t nonfinite = 0;
  float threshold[2] = {tuning.hint, tuning.bound_hint};
  const int32_t filled =
      select_row<true>(sb,
                       scores,
                       pools,
                       padded,
                       std::min(kCount, pools),
                       /*subtract=*/true,
                       /*ids=*/nullptr,
                       /*id_base=*/0.0f,
                       /*values=*/false,
                       &nonfinite,
                       tuning,
                       threshold,
                       rows <= 32 ? 2 * kBoundMin : kBoundMin);
  tuning.hint = threshold[0];
  tuning.bound_hint = threshold[1];
  if (filled < kCount) {
    __bang_write_value(sb->picked + filled, kCount - filled, -1.0f);
  }
  __bang_float2int32(
      reinterpret_cast<int32_t*>(sb->picked_ids), sb->picked, kCount, 0);
  __sync_compute();
  __memcpy(ids, sb->picked_ids, kCount * sizeof(int32_t), NRAM2GDRAM);
}

template <int32_t SubTile,
          bool TableInt64,
          bool SingleRow,
          typename Params = PoolScoreParams,
          bool LocalSelect = false,
          bool Prefetch = false>
__mlu_global__ void pool_score_device_short_history_fast(
    Params p,
    int32_t total_tasks,
    int32_t base_slices_per_req,
    int32_t extra_reqs) {
  constexpr bool kIndexer = std::is_same_v<Params, DecodeIndexerParams>;
  static_assert(!kIndexer || (SingleRow && !TableInt64));
  static_assert(!Prefetch || (kIndexer && LocalSelect));
  if constexpr (kIndexer) {
    if (__is_mpu()) {
      if constexpr (!LocalSelect) {
        __sync_all();
      }
      return;
    }
  }
  static_assert(SubTile % 64 == 0 && SubTile >= 64,
                "SubTile must be a positive multiple of 64");
  constexpr int32_t kQRows = SingleRow ? 1 : kMaxQueryRows;
  constexpr int32_t kQCols = kQRows * kHeads;
  constexpr int32_t kKeySlotBytes = SubTile * kDim * sizeof(bfloat16_t);
  constexpr int32_t kQueryBufBytes = kQCols * kDim * sizeof(bfloat16_t);
  constexpr int32_t kIdBytes = TableInt64 ? 8 : 4;
  // For visible <= 2048 or non-finite scores, select_row falls back
  // to group_maxima. Top-512 requires 1024 columns, so 4608 entries
  // require five complete rows before any prefetch descriptor can start.
  constexpr int32_t kOutFloats = Prefetch    ? 5120
                                 : SingleRow ? kCoalesceOutFloatsSingle
                                             : kCoalesceOutFloatsMulti;

  // The first tile of the next row can arrive while selection is
  // reading the current row. Keep the selector outside that DMA range.
  constexpr int32_t kSelectOffset = Prefetch ? kKeySlotBytes : 0;
  constexpr int32_t kStorageBytes =
      kIndexer ? std::max<int32_t>(2 * kKeySlotBytes,
                                   kSelectOffset + sizeof(DecodeSelectStorage))
               : 2 * kKeySlotBytes;
  __nram__ uint8_t pooled_raw[kStorageBytes] __attribute__((aligned(128)));
  auto* select_storage =
      reinterpret_cast<DecodeSelectStorage*>(pooled_raw + kSelectOffset);
  bool prefetched = false;
  SelectTuning tuning;
  __nram__ uint8_t queries_raw[kQueryBufBytes] __attribute__((aligned(128)));
  __nram__ uint8_t packed_queries_raw[SingleRow ? 128 : kQueryBufBytes]
      __attribute__((aligned(128)));
  __nram__ float dots[kQCols * SubTile] __attribute__((aligned(128)));
  __nram__ float results[SingleRow ? 32 : (kQRows * SubTile)]
      __attribute__((aligned(128)));
  __nram__ float out_buf[kOutFloats] __attribute__((aligned(128)));
  __nram__ uint32_t
      all_gather_offsets[(Prefetch ? kPrefetchPages : kMaxCachedPages) *
                         kGroupsPerPage] __attribute__((aligned(128)));
  __nram__ uint32_t desc_tmp[6 * kDescBatchPages] __attribute__((aligned(128)));
  __nram__ uint8_t
      page_id_cache[(Prefetch ? kPrefetchPages : kMaxCachedPages) * kIdBytes]
      __attribute__((aligned(128)));
  __nram__ uint8_t fresh_scratch[3072] __attribute__((aligned(128)));
  __nram__ float gamma[kDim] __attribute__((aligned(128)));
  __nram__ int32_t visible32[kQRows] __attribute__((aligned(64)));
  __nram__ int64_t visible64[kQRows] __attribute__((aligned(64)));
  __nram__ uint8_t request_offsets[(RequestMetadataGeometry::kCapacity + 1) *
                                   sizeof(int64_t)]
      __attribute__((aligned(RequestMetadataGeometry::kAlignmentBytes)));
  __nram__ uint8_t
      request_bounds[2 * RequestMetadataGeometry::kCapacity * sizeof(int64_t)]
      __attribute__((aligned(RequestMetadataGeometry::kAlignmentBytes)));

  // Separate __wram__ symbols for valid per-LT WRAM addressing!
  __wram__ bfloat16_t filters0[SubTile * kDim];
  __wram__ bfloat16_t filters1[SubTile * kDim];

  bfloat16_t* pooled_bf0 = reinterpret_cast<bfloat16_t*>(pooled_raw);
  bfloat16_t* pooled_bf1 =
      reinterpret_cast<bfloat16_t*>(pooled_raw + kKeySlotBytes);
  bfloat16_t* queries = reinterpret_cast<bfloat16_t*>(queries_raw);
  bfloat16_t* packed_queries =
      reinterpret_cast<bfloat16_t*>(packed_queries_raw);

  const float score_scale = 0.08838834764831845f;  // 1.0f / sqrtf(128.0f)
  const uint32_t page_bytes =
      static_cast<uint32_t>(p.cache.stride[0] * sizeof(bfloat16_t));
  const uint32_t tok_bytes =
      static_cast<uint32_t>(p.cache.stride[2] * sizeof(bfloat16_t));
  const uint32_t off0 = 3u * tok_bytes + kDim * sizeof(bfloat16_t);
  const uint32_t off1 = 7u * tok_bytes + kDim * sizeof(bfloat16_t);
  const uint32_t off2 = 11u * tok_bytes + kDim * sizeof(bfloat16_t);
  const uint32_t off3 = 15u * tok_bytes + kDim * sizeof(bfloat16_t);
  const uint32_t total_pages = static_cast<uint32_t>((p.groups + 3) >> 2);
  const int32_t vis_bytes = p.visible.int64 ? 8 : 4;
  const bool table_dense_row = kIndexer || (p.table.stride[1] == 1);
  const bool vis_dense = (p.visible.stride[0] == 1);
  bool gamma_ready = false;

  // Cache request metadata in NRAM. For TableInt64=false keep the lean int32
  // prologue (zero I-cache overhead on int32 workloads); for TableInt64=true
  // also cache int64 metadata and read via 32-bit NRAM scalar pairs.
  const bool meta_ready =
      !kIndexer &&
      (TableInt64 || (!p.offsets.int64 && !p.commit_bounds.int64)) &&
      cache_request_metadata(p, request_offsets, request_bounds);
  const auto* cached_offsets32 =
      reinterpret_cast<const int32_t*>(request_offsets);
  const auto* cached_bounds32 =
      reinterpret_cast<const int32_t*>(request_bounds);
  // These two arrays are disjoint from all scoring and selection scratch.
  // The indexer has no host-provided offsets/bounds, so reuse their storage.
  auto* lengths = reinterpret_cast<int32_t*>(request_bounds);
  if constexpr (kIndexer) {
    static_assert(sizeof(request_offsets) >=
                  (kDecodeIndexerMaxBatch + 1) * sizeof(int32_t));
    static_assert(sizeof(request_bounds) >=
                  kDecodeIndexerMaxBatch * sizeof(int32_t));
    auto* cumulative = reinterpret_cast<int32_t*>(request_offsets);
    __memcpy_io0_async(
        cumulative, p.kv_cu_lens, (p.batch + 1) * sizeof(int32_t), GDRAM2NRAM);
    __memcpy_io1_async(visible32, p.valid, sizeof(int32_t), GDRAM2NRAM);
    __sync_io();
    const int32_t active = std::min<int32_t>(
        p.batch, std::max<int32_t>(0, __load_nram(visible32)));
    for (int32_t i = 0; i < active; ++i) {
      lengths[i] = cumulative[i + 1] - cumulative[i];
    }
    for (int32_t i = active; i < p.batch; ++i) {
      lengths[i] = 0;
    }
    __sync_compute();
    if (taskId == 0) {
      __memcpy_io1_async(
          p.visible.data, lengths, p.batch * sizeof(int32_t), NRAM2GDRAM);
    }
  }
  const uint32_t extra_task_boundary =
      static_cast<uint32_t>(extra_reqs * (base_slices_per_req + 1));

  for (uint32_t task = static_cast<uint32_t>(taskId);
       task < static_cast<uint32_t>(total_tasks);
       task += static_cast<uint32_t>(taskDim)) {
    const bool has_lead = prefetched;
    prefetched = false;
    uint32_t request = 0;
    uint32_t slice = 0;
    uint32_t slices = static_cast<uint32_t>(base_slices_per_req);
    if (task < extra_task_boundary) {
      slices = static_cast<uint32_t>(base_slices_per_req + 1);
      request = task / slices;
      slice = task % slices;
    } else {
      const uint32_t rem = task - extra_task_boundary;
      request = static_cast<uint32_t>(extra_reqs) + rem / slices;
      slice = rem % slices;
    }

    int64_t row_begin = 0;
    int64_t row_end = 0;
    int64_t commit_begin = 0;
    int64_t complete_end = 0;
    if constexpr (kIndexer) {
      row_begin = request;
      row_end = row_begin + 1;
      const int32_t length = __load_nram(lengths + request);
      complete_end = length > 0 ? length >> 2 : 0;
      commit_begin = length > 0 ? (length - 1) >> 2 : 0;
    } else if constexpr (!TableInt64) {
      row_begin = meta_ready
                      ? static_cast<int64_t>(cached_offsets32[request])
                      : integer_at(p.offsets, request * p.offsets.stride[0]);
      row_end =
          meta_ready
              ? static_cast<int64_t>(cached_offsets32[request + 1u])
              : integer_at(p.offsets, (request + 1) * p.offsets.stride[0]);
      if (row_begin >= row_end) {
        continue;
      }
      commit_begin = meta_ready
                         ? static_cast<int64_t>(cached_bounds32[2u * request])
                         : integer_at(p.commit_bounds,
                                      request * p.commit_bounds.stride[0]);
      complete_end =
          meta_ready ? static_cast<int64_t>(cached_bounds32[2u * request + 1u])
                     : integer_at(p.commit_bounds,
                                  request * p.commit_bounds.stride[0] +
                                      p.commit_bounds.stride[1]);
    } else {
      row_begin = meta_ready
                      ? (p.offsets.int64
                             ? load_nram_i64(request_offsets, request)
                             : static_cast<int64_t>(cached_offsets32[request]))
                      : integer_at(p.offsets, request * p.offsets.stride[0]);
      row_end =
          meta_ready
              ? (p.offsets.int64
                     ? load_nram_i64(request_offsets, request + 1u)
                     : static_cast<int64_t>(cached_offsets32[request + 1u]))
              : integer_at(p.offsets, (request + 1) * p.offsets.stride[0]);
      if (row_begin >= row_end) {
        continue;
      }
      commit_begin =
          meta_ready
              ? (p.commit_bounds.int64
                     ? load_nram_i64(request_bounds, 2u * request)
                     : static_cast<int64_t>(cached_bounds32[2u * request]))
              : integer_at(p.commit_bounds,
                           request * p.commit_bounds.stride[0]);
      complete_end =
          meta_ready
              ? (p.commit_bounds.int64
                     ? load_nram_i64(request_bounds, 2u * request + 1u)
                     : static_cast<int64_t>(cached_bounds32[2u * request + 1u]))
              : integer_at(p.commit_bounds,
                           request * p.commit_bounds.stride[0] +
                               p.commit_bounds.stride[1]);
    }
    // Keep row_end - row_begin in 64-bit GPRs (avoids cncc 5.6.5 32-bit sub +
    // dirty-upper-bits add.gpr.s64 miscompilation when meta_ready is merged).
    asm volatile("" : "+r"(row_begin), "+r"(row_end));
    const int32_t row_count =
        SingleRow ? 1 : static_cast<int32_t>(row_end - row_begin);

    int64_t task_page_begin = 0;
    int64_t task_page_end = 0;
    compute_slice_pages<SubTile, SingleRow>(total_pages,
                                            slices,
                                            slice,
                                            commit_begin,
                                            complete_end,
                                            task_page_begin,
                                            task_page_end);
    if (task_page_begin >= task_page_end) {
      continue;
    }

    // Overlap visible + first sub-slice page IDs (IO0) with query load (IO1).
    void* vis_dst = p.visible.int64 ? static_cast<void*>(visible64)
                                    : static_cast<void*>(visible32);
    const auto* vis_src = static_cast<const char*>(p.visible.data) +
                          row_begin * p.visible.stride[0] * vis_bytes;
    if constexpr (SingleRow && !kIndexer) {
      __memcpy_io0_async(vis_dst, vis_src, vis_bytes, GDRAM2NRAM);
    } else if constexpr (!kIndexer) {
      if (vis_dense) {
        __memcpy_io0_async(vis_dst, vis_src, row_count * vis_bytes, GDRAM2NRAM);
      } else {
        __memcpy_io0_async(
            vis_dst,
            vis_src,
            vis_bytes,
            GDRAM2NRAM,
            vis_bytes,
            static_cast<uint32_t>(p.visible.stride[0] * vis_bytes),
            row_count - 1);
      }
    }

    const auto* q_src = static_cast<const bfloat16_t*>(p.query.data) +
                        row_begin * p.query.stride[0];
    __memcpy_io1_async(queries,
                       q_src,
                       row_count * kHeads * kDim * sizeof(bfloat16_t),
                       GDRAM2NRAM);

    // Cap each sub-slice so page_id_cache and out_buf ALWAYS fit NRAM, enabling
    // the full 3-way concurrent double-buffered pipeline even on huge slices
    // (e.g. B>=17 span=4 or context > 32k tokens) with zero fallback cliff.
    // Use compile-time constants for row_count in [1..kMaxQueryRows] to avoid
    // runtime integer division (and cncc -O3 div/loop miscompilation on i64).
    int32_t max_sub_pages = kMaxCachedPages;
    if constexpr (!SingleRow) {
      int32_t out_cap_pages = SubTile >> 2;
      if (row_count <= 1) {
        out_cap_pages = kMaxCachedPages;
      } else if (row_count == 2) {
        out_cap_pages = ((kOutFloats - 16) / 2) >> 2;
      } else if (row_count == 3) {
        out_cap_pages = ((kOutFloats - 16) / 3) >> 2;
      } else if (row_count == 4) {
        out_cap_pages = ((kOutFloats - 16) / 4) >> 2;
      } else if (row_count == 5) {
        out_cap_pages = ((kOutFloats - 16) / 5) >> 2;
      } else if (row_count == 6) {
        out_cap_pages = ((kOutFloats - 16) / 6) >> 2;
      } else if (row_count <= 8) {
        out_cap_pages = ((kOutFloats - 16) / 8) >> 2;
      } else if (row_count <= 11) {
        out_cap_pages = ((kOutFloats - 16) / 11) >> 2;
      } else if (row_count <= 15) {
        out_cap_pages = ((kOutFloats - 16) / 15) >> 2;
      } else {
        out_cap_pages = ((kOutFloats - 16) / 16) >> 2;
      }
      if (out_cap_pages < max_sub_pages) {
        max_sub_pages = out_cap_pages;
      }
    }

    const int64_t first_sub_end =
        std::min<int64_t>(task_page_end, task_page_begin + max_sub_pages);
    const int32_t first_sub_pages =
        static_cast<int32_t>(first_sub_end - task_page_begin);
    {
      const auto* tbl_src =
          static_cast<const char*>(p.table.data) +
          (request * p.table.stride[0] + task_page_begin * p.table.stride[1]) *
              kIdBytes;
      if (table_dense_row) {
        __memcpy_io0_async(
            page_id_cache, tbl_src, first_sub_pages * kIdBytes, GDRAM2NRAM);
      } else {
        __memcpy_io0_async(page_id_cache,
                           tbl_src,
                           kIdBytes,
                           GDRAM2NRAM,
                           kIdBytes,
                           static_cast<uint32_t>(p.table.stride[1] * kIdBytes),
                           static_cast<uint32_t>(first_sub_pages - 1));
      }
    }

    asm volatile("sync.pio0.pio1.csimd.cmv;\n\t" ::: "memory");

    const int64_t v0 =
        kIndexer          ? static_cast<int64_t>(__load_nram(lengths + request))
        : p.visible.int64 ? load_nram_i64(visible64, 0u)
                          : static_cast<int64_t>(visible32[0]);
    int64_t min_vis = v0;
    int64_t max_vis = v0;
    if constexpr (!SingleRow) {
      if (!p.visible.int64) {
        for (int32_t r = 1; r < row_count; ++r) {
          const int64_t v = static_cast<int64_t>(visible32[r]);
          min_vis = std::min(min_vis, v);
          max_vis = std::max(max_vis, v);
        }
      } else {
        for (int32_t r = 1; r < row_count; ++r) {
          const int64_t v = load_nram_i64(visible64, static_cast<uint32_t>(r));
          min_vis = std::min(min_vis, v);
          max_vis = std::max(max_vis, v);
        }
      }
    }

    const bfloat16_t* q_for_conv = queries;
    if constexpr (!SingleRow) {
      if (row_count > 1) {
        __memcpy_async(packed_queries,
                       queries,
                       kDim * sizeof(bfloat16_t),
                       NRAM2NRAM,
                       kDim * sizeof(bfloat16_t),
                       row_count - 1,
                       row_count * kDim * sizeof(bfloat16_t),
                       kHeads - 1,
                       kHeads * kDim * sizeof(bfloat16_t),
                       row_count - 1,
                       kDim * sizeof(bfloat16_t),
                       kHeads - 1);
        q_for_conv = packed_queries;
      }
    }

    for (int64_t slice_page_begin = task_page_begin;
         slice_page_begin < task_page_end;
         slice_page_begin += max_sub_pages) {
      const int64_t slice_page_end =
          std::min<int64_t>(task_page_end, slice_page_begin + max_sub_pages);
      if (slice_page_begin > task_page_begin) {
        asm volatile("sync.pio0.pio1.pmv.psimd.csimd.cmv.cio0.cio1;\n\t" ::
                         : "memory");
        const int32_t sub_pages =
            static_cast<int32_t>(slice_page_end - slice_page_begin);
        const auto* tbl_src = static_cast<const char*>(p.table.data) +
                              (request * p.table.stride[0] +
                               slice_page_begin * p.table.stride[1]) *
                                  kIdBytes;
        if (table_dense_row) {
          __memcpy_io0_async(
              page_id_cache, tbl_src, sub_pages * kIdBytes, GDRAM2NRAM);
        } else {
          __memcpy_io0_async(
              page_id_cache,
              tbl_src,
              kIdBytes,
              GDRAM2NRAM,
              kIdBytes,
              static_cast<uint32_t>(p.table.stride[1] * kIdBytes),
              static_cast<uint32_t>(sub_pages - 1));
        }
        asm volatile("sync.pio0.csimd;\n\t" ::: "memory");
      }
      const int64_t slice_group_begin = slice_page_begin << 2;
      const int64_t slice_group_end = std::min(p.groups, slice_page_end << 2);
      const int32_t total_slice_groups =
          static_cast<int32_t>(slice_group_end - slice_group_begin);

      const int32_t num_chunks =
          static_cast<int32_t>((total_slice_groups + SubTile - 1) / SubTile);

      const int64_t vis_cap = max_vis > 0 ? (max_vis >> 2) : 0;
      const int64_t pure_limit =
          (commit_begin >= complete_end)
              ? std::min(slice_group_end, std::min(complete_end, vis_cap))
              : std::min(
                    slice_group_end,
                    std::min(commit_begin, std::min(complete_end, vis_cap)));
      int32_t pipe_chunks = 0;
      if (pure_limit > slice_group_begin) {
        pipe_chunks =
            static_cast<int32_t>((pure_limit - slice_group_begin) / SubTile);
        if (pipe_chunks < num_chunks) {
          const int64_t last_start =
              slice_group_begin + int64_t{pipe_chunks} * SubTile;
          const int64_t last_end =
              std::min<int64_t>(slice_group_end, last_start + SubTile);
          const int64_t last_valid_end = std::min(last_end, complete_end);
          if (last_valid_end > last_start && commit_begin >= last_valid_end &&
              max_vis >= (last_start + 1) * kPoolSize) {
            ++pipe_chunks;
          }
        }
      }

      const int64_t hist_end =
          std::min(slice_group_end, std::min(commit_begin, complete_end));
      const int32_t hist_pages =
          (max_vis >= (slice_group_begin + 1) * kPoolSize &&
           hist_end > slice_group_begin)
              ? static_cast<int32_t>(((hist_end - slice_group_begin) + 3) >> 2)
              : 0;

      // Overlapped offset pre-build: launch Gather(0) immediately, then build
      // remaining offsets on SIMD while Gather(0) runs on IO0+IO1!
      if (pipe_chunks > 0) {
        const int32_t c0_groups = static_cast<int32_t>(
            std::min<int64_t>(SubTile, slice_group_end - slice_group_begin));
        const int32_t c0_valid = static_cast<int32_t>(
            std::min<int64_t>(c0_groups, complete_end - slice_group_begin));
        const int32_t c0_pages = (c0_valid + 3) >> 2;
        build_gather_offsets_u32<TableInt64>(all_gather_offsets,
                                             desc_tmp,
                                             page_id_cache,
                                             c0_pages,
                                             page_bytes,
                                             off0,
                                             off1,
                                             off2,
                                             off3);
        asm volatile("sync.psimd.cio0.cio1;\n\t" ::: "memory");
        if (!has_lead) {
          issue_dual_gather(
              pooled_bf0, p.cache.data, all_gather_offsets, c0_valid);
        }
        if (hist_pages > c0_pages) {
          for (int32_t p0 = c0_pages; p0 < hist_pages; p0 += kDescBatchPages) {
            const int32_t bp = std::min(kDescBatchPages, hist_pages - p0);
            build_gather_offsets_u32<TableInt64>(all_gather_offsets + (p0 << 2),
                                                 desc_tmp,
                                                 page_id_cache + p0 * kIdBytes,
                                                 bp,
                                                 page_bytes,
                                                 off0,
                                                 off1,
                                                 off2,
                                                 off3);
          }
          asm volatile("sync.psimd.cio0.cio1;\n\t" ::: "memory");
        }
      } else if (hist_pages > 0) {
        for (int32_t p0 = 0; p0 < hist_pages; p0 += kDescBatchPages) {
          const int32_t bp = std::min(kDescBatchPages, hist_pages - p0);
          build_gather_offsets_u32<TableInt64>(all_gather_offsets + (p0 << 2),
                                               desc_tmp,
                                               page_id_cache + p0 * kIdBytes,
                                               bp,
                                               page_bytes,
                                               off0,
                                               off1,
                                               off2,
                                               off3);
        }
        asm volatile("sync.psimd.cio0.cio1;\n\t" ::: "memory");
      }

      // === TRUE 3-WAY CONCURRENT (IO || MV || SIMD) HOT LOOP ===
      for (int32_t c = 0; c < pipe_chunks; ++c) {
        const int32_t cur = c & 1;
        const int32_t nxt = cur ^ 1;
        bfloat16_t* cur_pooled = (cur == 0) ? pooled_bf0 : pooled_bf1;
        bfloat16_t* nxt_pooled = (nxt == 0) ? pooled_bf0 : pooled_bf1;
        bfloat16_t* cur_filter = (cur == 0) ? filters0 : filters1;
        const int64_t chunk_start = slice_group_begin + int64_t{c} * SubTile;
        const int32_t chunk_groups = static_cast<int32_t>(
            std::min<int64_t>(SubTile, slice_group_end - chunk_start));
        const int32_t cur_valid = static_cast<int32_t>(
            std::min<int64_t>(chunk_groups, complete_end - chunk_start));
        const int32_t co = ((chunk_groups + 15) >> 4) << 4;

        if (c > 0 && c + 1 < pipe_chunks) {
          asm volatile("sync.pmv.cio0.cio1;\n\t" ::: "memory");
        }

        if (cur_valid < co) {
          __bang_write_value(cur_pooled + cur_valid * kDim,
                             (co - cur_valid) * kDim,
                             static_cast<bfloat16_t>(0));
          asm volatile("sync.pio0.pio1.psimd.cmv;\n\t" ::: "memory");
        } else {
          asm volatile("sync.pio0.pio1.cmv;\n\t" ::: "memory");
        }
        if (co == SubTile) {
          __bang_load_matrix_async(cur_filter,
                                   cur_pooled,
                                   NRAM2WRAM,
                                   SubTile,
                                   kDim,
                                   kDim * sizeof(bfloat16_t));
        } else {
          __bang_load_matrix_async(cur_filter,
                                   cur_pooled,
                                   NRAM2WRAM,
                                   co,
                                   kDim,
                                   kDim * sizeof(bfloat16_t));
        }

        if (c + 1 < pipe_chunks) {
          const int64_t nxt_start = chunk_start + SubTile;
          const int32_t nxt_groups = static_cast<int32_t>(
              std::min<int64_t>(SubTile, slice_group_end - nxt_start));
          const int32_t nxt_valid = static_cast<int32_t>(
              std::min<int64_t>(nxt_groups, complete_end - nxt_start));
          issue_dual_gather(nxt_pooled,
                            p.cache.data,
                            all_gather_offsets + (c + 1) * SubTile,
                            nxt_valid);
        }

        if (c > 0 && c + 1 < pipe_chunks) {
          asm volatile("sync.psimd.cmv;\n\t" ::: "memory");
        }

        asm volatile("sync.pmv.csimd;\n\t" ::: "memory");
        __bang_conv(dots,
                    q_for_conv,
                    cur_filter,
                    kDim,
                    row_count * kHeads,
                    1,
                    1,
                    1,
                    1,
                    1,
                    co);
        const int32_t head_elems = row_count * co;
        __bang_relu(dots, dots, kHeads * head_elems);
        const int32_t out_col = c * SubTile;
        float* dst_res =
            (SingleRow || row_count == 1) ? (out_buf + out_col) : results;
        __bang_fusion(FUSION_FAA,
                      dst_res,
                      dots,
                      dots + head_elems,
                      dots + 2 * head_elems,
                      head_elems,
                      head_elems);
        __bang_fusion(FUSION_FAM,
                      dst_res,
                      dst_res,
                      dots + 3 * head_elems,
                      score_scale,
                      head_elems,
                      head_elems);

        if (cur_valid < chunk_groups ||
            min_vis < (chunk_start + chunk_groups) * kPoolSize) {
          if constexpr (SingleRow) {
            const int32_t row_valid = static_cast<int32_t>(std::min<int64_t>(
                cur_valid, std::max<int64_t>(0, vis_cap - chunk_start)));
            if (row_valid < chunk_groups) {
              __bang_write_value(
                  dst_res + row_valid, chunk_groups - row_valid, -INFINITY);
            }
          } else {
            for (int32_t r = 0; r < row_count; ++r) {
              float* res_row = dst_res + r * co;
              const int64_t v =
                  p.visible.int64
                      ? load_nram_i64(visible64, static_cast<uint32_t>(r))
                      : static_cast<int64_t>(visible32[r]);
              const int64_t complete = v > 0 ? (v >> 2) : 0;
              const int32_t row_valid = static_cast<int32_t>(std::min<int64_t>(
                  cur_valid, std::max<int64_t>(0, complete - chunk_start)));
              if (row_valid < chunk_groups) {
                __bang_write_value(
                    res_row + row_valid, chunk_groups - row_valid, -INFINITY);
              }
            }
          }
        }

        if constexpr (!SingleRow) {
          if (row_count > 1) {
            asm volatile("sync.psimd.cmv;\n\t" ::: "memory");
            __memcpy_async(out_buf + out_col,
                           dst_res,
                           chunk_groups * sizeof(float),
                           NRAM2NRAM,
                           total_slice_groups * sizeof(float),
                           co * sizeof(float),
                           row_count - 1);
          }
        }
      }

      // === COMPACT POST-LOOP COMMIT / MASKED TAIL ===
      if (pipe_chunks < num_chunks) {
        if (pipe_chunks > 0) {
          if constexpr (SingleRow) {
            // Overlap post-loop IO0/IO1 gather with final hot-loop SIMD
            // scoring: only wait for MV load_matrix to finish reading
            // pooled_bf0/1 (SIMD is in-order and does not touch pooled_bf0/1).
            asm volatile("sync.pio0.pio1.pmv.cio0.cio1;\n\t" ::: "memory");
          } else {
            asm volatile("sync.pio0.pio1.pmv.psimd.csimd.cmv.cio0.cio1;\n\t" ::
                             : "memory");
          }
        }
        for (int32_t c = pipe_chunks; c < num_chunks; ++c) {
          const int64_t chunk_start = slice_group_begin + int64_t{c} * SubTile;
          const int32_t cur_groups = static_cast<int32_t>(
              std::min<int64_t>(SubTile, slice_group_end - chunk_start));
          const int32_t cur_valid = static_cast<int32_t>(std::min<int64_t>(
              cur_groups, std::max<int64_t>(0, complete_end - chunk_start)));
          const int32_t cur_old = static_cast<int32_t>(std::min<int64_t>(
              cur_valid, std::max<int64_t>(0, commit_begin - chunk_start)));
          const int32_t cur_fresh = cur_valid - cur_old;
          const bool need_score =
              (max_vis >= (chunk_start + 1) * kPoolSize) && (cur_valid > 0);
          const int32_t out_col = c * SubTile;

          // Balanced dual-channel IO0+IO1 gather even when cur_fresh > 0!
          if (need_score && cur_old > 0) {
            const uint32_t* offs = all_gather_offsets + out_col;
            if (cur_fresh == 0 || cur_fresh > 2) {
              issue_dual_gather(pooled_bf0, p.cache.data, offs, cur_old);
            } else if (cur_old >= 64) {
              const int32_t tail_io0 = 24;
              const int32_t dual_old = cur_old - tail_io0;
              issue_dual_gather(pooled_bf0, p.cache.data, offs, dual_old);
              __gather_io0_async(pooled_bf0 + dual_old * kDim,
                                 p.cache.data,
                                 offs + dual_old,
                                 kDim * sizeof(bfloat16_t),
                                 GDRAM2NRAM,
                                 kDim * sizeof(bfloat16_t),
                                 tail_io0);
            } else {
              __gather_io0_async(pooled_bf0,
                                 p.cache.data,
                                 offs,
                                 kDim * sizeof(bfloat16_t),
                                 GDRAM2NRAM,
                                 kDim * sizeof(bfloat16_t),
                                 cur_old);
            }
          }

          if (cur_fresh > 0) {
            if (cur_fresh > 2) {
              prepare_fresh_range_batched<TableInt64>(
                  pooled_bf0 + cur_old * kDim,
                  pooled_bf1,
                  fresh_scratch,
                  page_id_cache,
                  slice_page_begin,
                  gamma,
                  &gamma_ready,
                  &p,
                  chunk_start + cur_old,
                  cur_fresh,
                  commit_begin,
                  complete_end);
            } else {
              prepare_fresh_range_io1<TableInt64>(pooled_bf0 + cur_old * kDim,
                                                  fresh_scratch,
                                                  page_id_cache,
                                                  slice_page_begin,
                                                  gamma,
                                                  &gamma_ready,
                                                  &p,
                                                  chunk_start + cur_old,
                                                  cur_fresh,
                                                  commit_begin,
                                                  complete_end);
            }
          }

          if (!need_score) {
            const int32_t rem_groups = total_slice_groups - out_col;
            if constexpr (SingleRow) {
              __bang_write_value(out_buf + out_col, rem_groups, -INFINITY);
            } else {
              for (int32_t r = 0; r < row_count; ++r) {
                __bang_write_value(out_buf + r * total_slice_groups + out_col,
                                   rem_groups,
                                   -INFINITY);
              }
            }
            if (cur_fresh > 0) {
              asm volatile("sync.pio0.pio1.csimd;\n\t" ::: "memory");
            }
            int64_t rem_fresh =
                std::max<int64_t>(chunk_start + cur_groups, commit_begin);
            const int64_t rem_end =
                std::min<int64_t>(slice_group_end, complete_end);
            while (rem_fresh < rem_end) {
              const int32_t batch = static_cast<int32_t>(
                  std::min<int64_t>(SubTile, rem_end - rem_fresh));
              if (batch > 2) {
                prepare_fresh_range_batched<TableInt64>(pooled_bf0,
                                                        pooled_bf1,
                                                        fresh_scratch,
                                                        page_id_cache,
                                                        slice_page_begin,
                                                        gamma,
                                                        &gamma_ready,
                                                        &p,
                                                        rem_fresh,
                                                        batch,
                                                        commit_begin,
                                                        complete_end);
              } else {
                prepare_fresh_range_io1<TableInt64>(pooled_bf0,
                                                    fresh_scratch,
                                                    page_id_cache,
                                                    slice_page_begin,
                                                    gamma,
                                                    &gamma_ready,
                                                    &p,
                                                    rem_fresh,
                                                    batch,
                                                    commit_begin,
                                                    complete_end);
              }
              asm volatile("sync.pio0.pio1.csimd;\n\t" ::: "memory");
              rem_fresh += batch;
            }
            break;
          }

          const int32_t co = ((cur_groups + 15) >> 4) << 4;
          if (cur_valid < co) {
            __bang_write_value(pooled_bf0 + cur_valid * kDim,
                               (co - cur_valid) * kDim,
                               static_cast<bfloat16_t>(0));
          }
          if (cur_fresh > 0 && cur_fresh <= 2) {
            // prepare_fresh_range_io1 already synchronized pio1->simd before
            // computing fresh rows; its trailing IO1 op is the NRAM2GDRAM
            // commit store (read-only on pooled_bf0), which overlaps with MV!
            asm volatile("sync.pio0.psimd.cmv;\n\t" ::: "memory");
          } else {
            asm volatile("sync.pio0.pio1.psimd.cmv;\n\t" ::: "memory");
          }
          __bang_load_matrix_async(filters0,
                                   pooled_bf0,
                                   NRAM2WRAM,
                                   co,
                                   kDim,
                                   kDim * sizeof(bfloat16_t));
          asm volatile("sync.pmv.csimd;\n\t" ::: "memory");
          __bang_conv(dots,
                      q_for_conv,
                      filters0,
                      kDim,
                      row_count * kHeads,
                      1,
                      1,
                      1,
                      1,
                      1,
                      co);
          const int32_t head_elems = row_count * co;
          __bang_relu(dots, dots, kHeads * head_elems);
          float* dst_res =
              (SingleRow || row_count == 1) ? (out_buf + out_col) : results;
          __bang_fusion(FUSION_FAA,
                        dst_res,
                        dots,
                        dots + head_elems,
                        dots + 2 * head_elems,
                        head_elems,
                        head_elems);
          __bang_fusion(FUSION_FAM,
                        dst_res,
                        dst_res,
                        dots + 3 * head_elems,
                        score_scale,
                        head_elems,
                        head_elems);
          if (cur_valid < cur_groups ||
              min_vis < (chunk_start + cur_groups) * kPoolSize) {
            if constexpr (SingleRow) {
              const int32_t row_valid = static_cast<int32_t>(std::min<int64_t>(
                  cur_valid, std::max<int64_t>(0, vis_cap - chunk_start)));
              if (row_valid < cur_groups) {
                __bang_write_value(
                    dst_res + row_valid, cur_groups - row_valid, -INFINITY);
              }
            } else {
              for (int32_t r = 0; r < row_count; ++r) {
                float* res_row = dst_res + r * co;
                const int64_t v =
                    p.visible.int64
                        ? load_nram_i64(visible64, static_cast<uint32_t>(r))
                        : static_cast<int64_t>(visible32[r]);
                const int64_t complete = v > 0 ? (v >> 2) : 0;
                const int32_t row_valid =
                    static_cast<int32_t>(std::min<int64_t>(
                        cur_valid,
                        std::max<int64_t>(0, complete - chunk_start)));
                if (row_valid < cur_groups) {
                  __bang_write_value(
                      res_row + row_valid, cur_groups - row_valid, -INFINITY);
                }
              }
            }
          }
          if constexpr (!SingleRow) {
            if (row_count > 1) {
              asm volatile("sync.psimd.cmv;\n\t" ::: "memory");
              __memcpy_async(out_buf + out_col,
                             dst_res,
                             cur_groups * sizeof(float),
                             NRAM2NRAM,
                             total_slice_groups * sizeof(float),
                             co * sizeof(float),
                             row_count - 1);
            }
          }
          if (c + 1 < num_chunks) {
            asm volatile("sync.pio0.pio1.pmv.psimd.csimd.cmv.cio0.cio1;\n\t" ::
                             : "memory");
          }
        }
      }

      if constexpr (LocalSelect) {
        // groups < 8192 and no sharding imply exactly one complete row.
        __sync();
        if constexpr (Prefetch) {
          constexpr int32_t kLeadPages = SubTile / kGroupsPerPage;
          static_assert(kLeadPages <= kDescBatchPages);
          const uint32_t next = request + kDecodeCores;
          if (next < p.batch &&
              __load_nram(lengths + next) > SubTile * kPoolSize) {
            const auto* table =
                static_cast<const char*>(p.table.data) +
                static_cast<int64_t>(next) * p.table.stride[0] * kIdBytes;
            __memcpy_io0_async(
                page_id_cache, table, kLeadPages * kIdBytes, GDRAM2NRAM);
            asm volatile("sync.pio0.csimd;\n\t" ::: "memory");
            build_gather_offsets_u32<false>(all_gather_offsets,
                                            desc_tmp,
                                            page_id_cache,
                                            kLeadPages,
                                            page_bytes,
                                            off0,
                                            off1,
                                            off2,
                                            off3);
            asm volatile("sync.psimd.cio0.cio1;\n\t" ::: "memory");
            issue_dual_gather(
                pooled_bf0, p.cache.data, all_gather_offsets, SubTile);
            prefetched = true;
          }
        }
        if (p.batch == 96 &&
            try_select_visible_pools(select_storage,
                                     out_buf,
                                     p.ids + request * kDecodeIndexerTopK,
                                     static_cast<int32_t>(p.groups),
                                     96,
                                     __load_nram(lengths + request))) {
          continue;
        }
        emit_decode_ids(select_storage,
                        out_buf,
                        p.ids + request * kDecodeIndexerTopK,
                        static_cast<int32_t>(p.groups),
                        static_cast<int32_t>(p.batch),
                        tuning);
        continue;
      }

      // Single coalesced GDRAM score store for the entire sub-slice!
      asm volatile("sync.psimd.pmv.cio0;\n\t" ::: "memory");
      if constexpr (SingleRow) {
        __memcpy_io0_async(p.scores + row_begin * p.groups + slice_group_begin,
                           out_buf,
                           total_slice_groups * sizeof(float),
                           NRAM2GDRAM);
      } else {
        if (row_count == 1) {
          __memcpy_io0_async(
              p.scores + row_begin * p.groups + slice_group_begin,
              out_buf,
              total_slice_groups * sizeof(float),
              NRAM2GDRAM);
        } else {
          __memcpy_io0_async(
              p.scores + row_begin * p.groups + slice_group_begin,
              out_buf,
              total_slice_groups * sizeof(float),
              NRAM2GDRAM,
              static_cast<uint32_t>(p.groups * sizeof(float)),
              static_cast<uint32_t>(total_slice_groups * sizeof(float)),
              row_count - 1);
        }
      }
    }  // end sub-slice loop
    if (task + static_cast<uint32_t>(taskDim) <
        static_cast<uint32_t>(total_tasks)) {
      asm volatile("sync.pio0.pio1.pmv.psimd.csimd.cmv.cio0.cio1;\n\t" ::
                       : "memory");
    }
  }
  __sync();
  if constexpr (kIndexer && !LocalSelect) {
    // Publish every shard before any core reloads a complete score row.
    __sync_all();
    for (int32_t row = taskId; row < p.batch; row += taskDim) {
      __memcpy(out_buf,
               p.scores + row * p.groups,
               p.groups * sizeof(float),
               GDRAM2NRAM);
      if (try_select_visible_pools(select_storage,
                                   out_buf,
                                   p.ids + row * kDecodeIndexerTopK,
                                   static_cast<int32_t>(p.groups),
                                   static_cast<int32_t>(p.batch),
                                   __load_nram(lengths + row))) {
        continue;
      }
      emit_decode_ids(select_storage,
                      out_buf,
                      p.ids + row * kDecodeIndexerTopK,
                      static_cast<int32_t>(p.groups),
                      static_cast<int32_t>(p.batch),
                      tuning);
    }
    __sync();
  }
}

inline bool can_use_fast_short_history(const PoolScoreParams& p,
                                       int32_t hardware_cores,
                                       int32_t nram_bytes,
                                       int32_t wram_bytes) {
  const int32_t vis_bytes = p.visible.int64 ? 8 : 4;
  const int32_t tbl_bytes = p.table.int64 ? 8 : 4;
  return p.historical_summaries && p.dim == kDim && p.heads == kHeads &&
         p.pool_size == kPoolSize && p.rotary_dim == kRotaryDim &&
         p.page_size == kPageSize && p.max_queries > 0 &&
         p.max_queries <= kMaxQueryRows && p.batch > 0 && p.groups > 0 &&
         p.groups <= UINT32_MAX / sizeof(float) && p.cache_offsets_fit_uint32 &&
         p.cache.stride[3] == 1 && p.cache.stride[0] >= 0 &&
         p.cache.stride[2] >= 0 &&
         p.cache.stride[2] <=
             INT32_MAX / static_cast<int32_t>(kPoolSize * sizeof(bfloat16_t)) &&
         p.query.stride[2] == 1 && p.query.stride[1] == kDim &&
         p.query.stride[0] == kHeads * kDim && p.table.stride[1] > 0 &&
         p.table.stride[1] <= INT32_MAX / tbl_bytes &&
         p.visible.stride[0] >= 0 &&
         p.visible.stride[0] <= INT32_MAX / vis_bytes && hardware_cores > 0 &&
         nram_bytes >= 512 * 1024 && wram_bytes >= 512 * 1024;
}

template <int32_t SubTile, bool SingleRow>
inline void dispatch_fast_subtile(cnrtQueue_t queue,
                                  cnrtDim3_t grid,
                                  cnrtFunctionType_t func_type,
                                  const PoolScoreParams& p,
                                  int32_t total_tasks,
                                  int32_t base_slices,
                                  int32_t extra_reqs) {
  if (p.table.int64) {
    pool_score_device_short_history_fast<SubTile, true, SingleRow>
        <<<grid, func_type, queue>>>(p, total_tasks, base_slices, extra_reqs);
  } else {
    pool_score_device_short_history_fast<SubTile, false, SingleRow>
        <<<grid, func_type, queue>>>(p, total_tasks, base_slices, extra_reqs);
  }
}

inline void launch_fast_short_history(cnrtQueue_t queue,
                                      const PoolScoreParams& p,
                                      int32_t hardware_cores,
                                      int32_t cores_per_cluster) {
  const int64_t total_pages = (p.groups + 3) >> 2;
  constexpr int64_t kMinPagesPerSlice = 8;
  const int64_t max_slices = std::max<int64_t>(
      1, (total_pages + kMinPagesPerSlice - 1) / kMinPagesPerSlice);
  int32_t base_slices = 1;
  int32_t extra_reqs = 0;
  int32_t total_tasks = static_cast<int32_t>(p.batch);
  if (p.batch < hardware_cores) {
    base_slices = static_cast<int32_t>(
        std::min<int64_t>(max_slices, hardware_cores / p.batch));
    if (base_slices < max_slices) {
      extra_reqs = static_cast<int32_t>(hardware_cores % p.batch);
    }
    total_tasks = static_cast<int32_t>(p.batch) * base_slices + extra_reqs;
  }
  const int32_t active_cores = std::min<int32_t>(total_tasks, hardware_cores);
  cnrtDim3_t grid = {static_cast<uint32_t>(active_cores), 1, 1};
  cnrtFunctionType_t func_type = cnrtFuncTypeBlock;
  if (cores_per_cluster == 4 && active_cores >= 4) {
    const uint32_t clusters = static_cast<uint32_t>((active_cores + 3) / 4);
    grid = {4u, clusters, 1u};
    func_type = cnrtFuncTypeUnion1;
  }
  const int64_t approx_slice_groups =
      (p.groups + base_slices - 1) / base_slices;
  if (p.max_queries == 1) {
    if (approx_slice_groups > 900) {
      dispatch_fast_subtile<384, true>(
          queue, grid, func_type, p, total_tasks, base_slices, extra_reqs);
    } else {
      dispatch_fast_subtile<256, true>(
          queue, grid, func_type, p, total_tasks, base_slices, extra_reqs);
    }
  } else {
    dispatch_fast_subtile<256, false>(
        queue, grid, func_type, p, total_tasks, base_slices, extra_reqs);
  }
}

}  // namespace fast_short
