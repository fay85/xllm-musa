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

namespace {

constexpr int32_t kW8A8DecodeMaxRows = 96;
constexpr int32_t kW8A8DecodeHidden = 2048;
constexpr int32_t kW8A8WramBankStride = 32768;

__mlu_func__ inline void w8a8_sync_io0_to_simd() {
  __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
}
__mlu_func__ inline void w8a8_sync_io1_to_simd() {
  __asm__ volatile("sync.pio1.csimd;\n\t" ::: "memory");
}
__mlu_func__ inline void w8a8_sync_io_to_simd() {
  __asm__ volatile("sync.pio0.csimd;\n\tsync.pio1.csimd;\n\t" ::: "memory");
}

__mlu_func__ inline void w8a8_ld3d_wram_io0(void* dst,
                                            const void* src,
                                            int32_t s0,
                                            int32_t d1,
                                            int32_t n1,
                                            int32_t d2,
                                            int32_t n2,
                                            int32_t sr1,
                                            int32_t sr2) {
  __asm__ volatile(
      "ld.3d.async.wram.gdram.io0 [%[dst]], [%[src]], %[s0], %[d1], %[n1], "
      "%[d2], %[n2], %[sr1], %[n1], %[sr2], %[n2];\n\t"
      :
      : [dst] "r"(dst),
        [src] "r"(src),
        [s0] "r"(s0),
        [d1] "r"(d1),
        [n1] "r"(n1),
        [d2] "r"(d2),
        [n2] "r"(n2),
        [sr1] "r"(sr1),
        [sr2] "r"(sr2)
      : "memory");
}

__mlu_func__ inline void w8a8_ld3d_wram_io1(void* dst,
                                            const void* src,
                                            int32_t s0,
                                            int32_t d1,
                                            int32_t n1,
                                            int32_t d2,
                                            int32_t n2,
                                            int32_t sr1,
                                            int32_t sr2) {
  __asm__ volatile(
      "ld.3d.async.wram.gdram.io1 [%[dst]], [%[src]], %[s0], %[d1], %[n1], "
      "%[d2], %[n2], %[sr1], %[n1], %[sr2], %[n2];\n\t"
      :
      : [dst] "r"(dst),
        [src] "r"(src),
        [s0] "r"(s0),
        [d1] "r"(d1),
        [n1] "r"(n1),
        [d2] "r"(d2),
        [n2] "r"(n2),
        [sr1] "r"(sr1),
        [sr2] "r"(sr2)
      : "memory");
}

__mlu_func__ inline void w8a8_load_wram_io0(int8_t* wram_slot,
                                            const int8_t* src,
                                            int32_t n_tile,
                                            int32_t row_bytes,
                                            int32_t full_row_bytes) {
  const int32_t lt_groups =
      static_cast<int32_t>(static_cast<uint32_t>(n_tile) >> 6);
  if (row_bytes == full_row_bytes && 4 * row_bytes <= 8192) {
    w8a8_ld3d_wram_io0(wram_slot,
                       src,
                       4 * row_bytes,
                       kW8A8WramBankStride,
                       15,
                       4 * row_bytes,
                       lt_groups - 1,
                       4 * row_bytes,
                       64 * row_bytes);
  } else {
    for (int32_t grp = 0; grp < lt_groups; ++grp) {
      w8a8_ld3d_wram_io0(wram_slot + grp * 4 * row_bytes,
                         src + static_cast<int64_t>(grp * 64) * full_row_bytes,
                         row_bytes,
                         row_bytes,
                         3,
                         kW8A8WramBankStride,
                         15,
                         full_row_bytes,
                         4 * full_row_bytes);
    }
  }
}

__mlu_func__ inline void w8a8_load_wram_io1(int8_t* wram_slot,
                                            const int8_t* src,
                                            int32_t n_tile,
                                            int32_t row_bytes,
                                            int32_t full_row_bytes) {
  const int32_t lt_groups =
      static_cast<int32_t>(static_cast<uint32_t>(n_tile) >> 6);
  if (row_bytes == full_row_bytes && 4 * row_bytes <= 8192) {
    w8a8_ld3d_wram_io1(wram_slot,
                       src,
                       4 * row_bytes,
                       kW8A8WramBankStride,
                       15,
                       4 * row_bytes,
                       lt_groups - 1,
                       4 * row_bytes,
                       64 * row_bytes);
  } else {
    for (int32_t grp = 0; grp < lt_groups; ++grp) {
      w8a8_ld3d_wram_io1(wram_slot + grp * 4 * row_bytes,
                         src + static_cast<int64_t>(grp * 64) * full_row_bytes,
                         row_bytes,
                         row_bytes,
                         3,
                         kW8A8WramBankStride,
                         15,
                         full_row_bytes,
                         4 * full_row_bytes);
    }
  }
}

__mlu_func__ inline void w8a8_load_wram_128_dual_io(int8_t* wram_slot,
                                                    const int8_t* src,
                                                    int32_t row_bytes,
                                                    int32_t full_row_bytes) {
  w8a8_load_wram_io0(wram_slot, src, 64, row_bytes, full_row_bytes);
  w8a8_load_wram_io1(wram_slot + 4 * row_bytes,
                     src + static_cast<int64_t>(64) * full_row_bytes,
                     64,
                     row_bytes,
                     full_row_bytes);
}

// Row-major IndexQ RMSNorm + RoPE matching decode_iq.h::prepare_iq<2048>
// for up to 64 rows per chunk.
__mlu_func__ void prepare_iq_row_major_chunk(const QsaProjectionParams& p,
                                             bfloat16_t* projected,
                                             int8_t* scratch_base,
                                             float* gamma,
                                             float* rope_scratch,
                                             int32_t valid,
                                             int64_t row_start) {
  constexpr int32_t kDim = 128;
  constexpr int32_t kRotary = 64;
  constexpr int32_t kCapacity = 64;
  constexpr int32_t kTile = kDim * kCapacity;
  constexpr int32_t kPlane = kRotary * kCapacity;
  float* q = reinterpret_cast<float*>(scratch_base);
  float* square = q + kTile;
  float* transpose = square + kTile;
  float* inverse = transpose + kTile;
  auto* cosine = reinterpret_cast<bfloat16_t*>(inverse + kCapacity);
  auto* sine = cosine + kPlane;
  auto* input = sine + kPlane;
  auto* rotated = input + kPlane;

  __memcpy_async(gamma, p.iq_gamma, kDim * sizeof(float), GDRAM2NRAM);
  copy_rows_gdram(cosine, p.cosine, row_start, kRotary, valid, GDRAM2NRAM);
  copy_rows_gdram(sine, p.sine, row_start, kRotary, valid, GDRAM2NRAM);
  __bang_bfloat162float(q, projected, valid * kDim);
  __bang_mul(square, q, q, valid * kDim);
  __sync();
  __bang_cycle_mul(q, q, gamma, valid * kDim, kDim);

  const int32_t paired =
      (p.rows == 96 ? valid : (valid > 32 ? (valid - 32) * 2 : 0)) & ~15;
  if (paired > 0) {
    __bang_transpose(transpose, square, paired, kDim);
    __bang_sumpool(inverse, transpose, paired, 1, kDim, 1, kDim, 1, 1);
    __bang_fusion(FUSION_FMA, inverse, inverse, 1.0f / kDim, p.eps, paired);
    __bang_rsqrt(inverse, inverse, paired);
    __bang_transpose(transpose, q, paired, kDim);
    __bang_cycle_mul(transpose, transpose, inverse, paired * kDim, paired);
    __bang_transpose(q, transpose, kDim, paired);
    __bang_float2bfloat16(projected, q, paired * kDim);
  }
  for (int32_t row = paired; row < valid; ++row) {
    const float sum = __bang_sum(square + row * kDim, kDim);
    const float inv = 1.0f / sqrtf(sum * (1.0f / kDim) + p.eps);
    __bang_mul_scalar(q + row * kDim, q + row * kDim, inv, kDim);
    __bang_float2bfloat16(projected + row * kDim, q + row * kDim, kDim);
  }

  constexpr int32_t kBytes = kRotary * sizeof(bfloat16_t);
  __sync();
  if (valid == 1) {
    __memcpy_async(input, projected, kBytes, NRAM2NRAM);
    __memcpy_async(rotated, projected + kRotary / 2, kBytes / 2, NRAM2NRAM);
    __memcpy_async(rotated + kRotary / 2, projected, kBytes / 2, NRAM2NRAM);
  } else {
    __memcpy_async(
        input, projected, kBytes, NRAM2NRAM, kBytes, 2 * kBytes, valid - 1);
    __memcpy_async(rotated,
                   projected + kRotary / 2,
                   kBytes / 2,
                   NRAM2NRAM,
                   kBytes,
                   2 * kBytes,
                   valid - 1);
    __memcpy_async(rotated + kRotary / 2,
                   projected,
                   kBytes / 2,
                   NRAM2NRAM,
                   kBytes,
                   2 * kBytes,
                   valid - 1);
  }
  auto* signs = reinterpret_cast<bfloat16_t*>(gamma);
  __bang_write_value(signs, kRotary / 2, static_cast<bfloat16_t>(-1.0f));
  __bang_write_value(
      signs + kRotary / 2, kRotary / 2, static_cast<bfloat16_t>(1.0f));
  __sync();
  __bang_cycle_mul(rotated, rotated, signs, valid * kRotary, kRotary);
  apply_rope_final_bf16(
      input, input, rotated, cosine, sine, rope_scratch, valid * kRotary);
  __sync();
  if (valid == 1) {
    __memcpy_async(projected, input, kBytes, NRAM2NRAM);
  } else {
    __memcpy_async(
        projected, input, kBytes, NRAM2NRAM, 2 * kBytes, kBytes, valid - 1);
  }
  sync_mv_to_io();
}

// Cluster-cooperative Union1 fused W8A8 QKV + BF16 Indexer decode projection
// for hidden=2048, dim=256, index_dim=128, rotary_dim=64, 1 <= rows <= 96.
// Clusters [0, qkv_clusters) cooperatively quantize x once into SRAM (4 IPUs
// in parallel, single-shot for B<=64) while preloading INT8 QKV weights.
// Clusters [qkv_clusters, total) stage BF16 x once into SRAM via MPU while
// preloading both 256 KB BF16 index weight tiles concurrently via dual-IO.
template <bool FuseIndexQuery>
__mlu_global__ void projection_prepare_w8a8_decode(QsaProjectionParams p,
                                                   int32_t qkv_clusters) {
  __nram__ int8_t nr[460 * 1024] __attribute__((aligned(128)));
  __wram__ int8_t wr[512 * 1024] __attribute__((aligned(128)));
  __mlu_shared__ int8_t sr[392 * 1024] __attribute__((aligned(128)));

  const int32_t valid_rows = static_cast<int32_t>(p.rows);
  if (valid_rows <= 0 || valid_rows > kW8A8DecodeMaxRows) {
    return;
  }
  const int32_t r_pad = ((valid_rows + 31) / 32) * 32;
  const int32_t cid = static_cast<int32_t>(taskIdY);
  const int32_t lid = static_cast<int32_t>(coreId);

  if (cid < qkv_clusters) {
    // ---------------- QKV INT8 Cluster (width = 256, K = 2048)
    // ----------------
    constexpr int32_t kK = kW8A8DecodeHidden;
    constexpr int32_t kW = 256;
    constexpr int32_t kNt = 128;
    constexpr int32_t kWramSlotB = 2 * 4 * kK;  // 16384 B/LT bank
    constexpr int32_t kScSlotF = 32;

    const int32_t n_qkv = 2 * (p.q_heads + p.kv_heads);
    const int32_t qkv_idx = cid * 4 + lid;
    const bool active = __is_ipu() && (qkv_idx < n_qkv);
    const int64_t head_id =
        (qkv_idx < p.q_heads + p.kv_heads)
            ? static_cast<int64_t>(qkv_idx)
            : static_cast<int64_t>(qkv_idx + p.index_heads + 1);
    const Head head = describe(p, active ? head_id : 0);
    const int64_t w_stride = p.qkv_weight.stride[0];
    const int8_t* w_base =
        static_cast<const int8_t*>(p.qkv_weight.data) + head.column * w_stride;

    float* sram_x_scale = reinterpret_cast<float*>(sr);
    int8_t* sram_xq = sr + 4 * kScSlotF * static_cast<int32_t>(sizeof(float));

    // Step 0: Cooperative 4-IPU x quantization -> SRAM || W tile 0 preload on
    // io1.
    if (__is_ipu()) {
      if (active) {
        w8a8_load_wram_io1(wr, w_base, kNt, kK, static_cast<int32_t>(w_stride));
      }
      const int32_t r0 = (valid_rows * lid) >> 2;
      const int32_t r1 = (valid_rows * (lid + 1)) >> 2;
      const int32_t mp = r1 - r0;
      if (mp > 0) {
        const int32_t blk = (mp <= 16) ? mp : 12;
        const int32_t sm_b = 8192;
        const int32_t xf_b = blk * kK * 4;
        const int32_t xbf_b = blk * kK * 2;
        float* smooth_f32 = reinterpret_cast<float*>(nr);
        float* x_f32 = reinterpret_cast<float*>(nr + sm_b);
        float* abs_buf = reinterpret_cast<float*>(nr + sm_b + xf_b);
        auto* x_bf = reinterpret_cast<bfloat16_t*>(nr + sm_b + 2 * xf_b);
        int8_t* xq_blk =
            reinterpret_cast<int8_t*>(x_bf);  // aliases x_bf after cvt
        float* aux = reinterpret_cast<float*>(nr + sm_b + 2 * xf_b + xbf_b);
        float* red64 = aux;
        float* red64_t = red64 + 32 * 64;
        float* pos127 = red64_t + 32 * 64;
        float* neg127 = pos127 + 64;
        float* ma_vec = neg127 + 64;
        float* sc_buf = ma_vec + 32;

        if (p.qkv_input_smooth != nullptr) {
          __memcpy_async(
              smooth_f32, p.qkv_input_smooth, kK * sizeof(float), GDRAM2NRAM);
        }
        __bang_write_value(pos127, 64, 127.0f);
        __bang_write_value(neg127, 64, -127.0f);
        __bang_write_value(sc_buf, kScSlotF, 0.0f);

        for (int32_t off = 0; off < mp; off += blk) {
          const int32_t cn = (off + blk <= mp) ? blk : (mp - off);
          const int32_t elems = cn * kK;
          if (off > 0) {
            __sync_move();
          }
          copy_rows_gdram(x_bf, p.input, r0 + off, kK, cn, GDRAM2NRAM);
          w8a8_sync_io0_to_simd();
          __bang_bfloat162float(x_f32, x_bf, elems);
          if (p.qkv_input_smooth != nullptr) {
            __bang_cycle_mul(x_f32, x_f32, smooth_f32, elems, kK);
          }
          __bang_abs(abs_buf, x_f32, elems);
          __bang_write_value(red64, 32 * 64, 0.0f);
          __bang_maxpool(red64, abs_buf, 64, cn, kK >> 6, 1, kK >> 6, 1, 1);
          __bang_transpose(red64_t, red64, 32, 64);
          __bang_maxpool(ma_vec, red64_t, 32, 64, 1, 64, 1, 1, 1);
          __sync_compute();
          for (int32_t r = 0; r < cn; ++r) {
            const float ma = ma_vec[r];
            sc_buf[off + r] = (ma > 1e-35f) ? (ma * (1.0f / 127.0f)) : 1.0f;
            const float inv_sc = (ma > 1e-35f) ? (127.0f / ma) : 0.0f;
            __bang_mul_scalar(x_f32 + r * kK, x_f32 + r * kK, inv_sc, kK);
          }
          __bang_cycle_minequal(x_f32, x_f32, pos127, elems, 64);
          __bang_cycle_maxequal(x_f32, x_f32, neg127, elems, 64);
          __bang_float2int8_rn(xq_blk, x_f32, elems, 0);
          sync_simd_to_mv();
          __memcpy_async(sram_xq + static_cast<int64_t>(r0 + off) * kK,
                         xq_blk,
                         static_cast<uint32_t>(elems),
                         NRAM2SRAM);
        }
        __memcpy(sram_x_scale + lid * kScSlotF,
                 sc_buf,
                 kScSlotF * sizeof(float),
                 NRAM2SRAM);
        __sync_move();
      }
    }
    __sync_cluster();
    if (!active) {
      return;
    }

    // Step 1: Load x_q + x_scale from SRAM, dual-IO preload W tile 1, run 2
    // convs.
    int8_t* x_q = nr;                                              // 192 KB
    float* x_scale = reinterpret_cast<float*>(nr + 196608);        // 512 B
    float* w_scale = reinterpret_cast<float*>(nr + 197120);        // 1024 B
    auto* projected = reinterpret_cast<bfloat16_t*>(nr + 198144);  // 48 KB
    float* acc = reinterpret_cast<float*>(nr + 247296);            // 48 KB
    float* rsc_bcast = reinterpret_cast<float*>(nr + 296448);      // 48 KB
    auto* bf_tile = reinterpret_cast<bfloat16_t*>(nr + 345600);    // 24 KB

    __memcpy(x_scale, sram_x_scale, 4 * kScSlotF * sizeof(float), SRAM2NRAM);
    for (int32_t i = 1; i < 4; ++i) {
      const int32_t a = (valid_rows * i) >> 2;
      const int32_t b = (valid_rows * (i + 1)) >> 2;
      for (int32_t k = a; k < b; ++k) {
        x_scale[k] = x_scale[i * kScSlotF + (k - a)];
      }
    }
    for (int32_t k = valid_rows; k < r_pad; ++k) {
      x_scale[k] = 0.0f;
    }
    __memcpy_async(
        x_q, sram_xq, static_cast<uint32_t>(valid_rows * kK), SRAM2NRAM);
    __memcpy_async(w_scale,
                   p.qkv_weight_scale + head.column,
                   kW * sizeof(float),
                   GDRAM2NRAM);
    __sync_compute();
    __bang_write_value(acc, kNt * r_pad, 0.0f);
    __bang_cycle_add(acc, acc, x_scale, kNt * r_pad, r_pad);
    __bang_transpose(rsc_bcast, acc, kNt, r_pad);
    __sync_move();
    w8a8_sync_io_to_simd();

    // Dual-IO preload W tile 1 (rows 128..255) into WRAM slot 1.
    w8a8_load_wram_128_dual_io(wr + kWramSlotB,
                               w_base + kNt * w_stride,
                               kK,
                               static_cast<int32_t>(w_stride));

    // Tile 0 (cols 0..127).
    __bang_conv(acc, x_q, wr, kK, valid_rows, 1, 1, 1, 1, 1, kNt, 0);
    __bang_cycle_mul(acc, acc, w_scale, valid_rows * kNt, kNt);
    __bang_mul(acc, acc, rsc_bcast, valid_rows * kNt);
    __bang_float2bfloat16(bf_tile, acc, valid_rows * kNt);
    sync_simd_to_mv();
    if (valid_rows == 1) {
      __memcpy_async(projected, bf_tile, kNt * sizeof(bfloat16_t), NRAM2NRAM);
    } else {
      __memcpy_async(projected,
                     bf_tile,
                     kNt * sizeof(bfloat16_t),
                     NRAM2NRAM,
                     kW * sizeof(bfloat16_t),
                     kNt * sizeof(bfloat16_t),
                     valid_rows - 1);
    }

    // Tile 1 (cols 128..255).
    w8a8_sync_io_to_simd();
    __bang_conv(
        acc, x_q, wr + kWramSlotB, kK, valid_rows, 1, 1, 1, 1, 1, kNt, 0);
    __bang_cycle_mul(acc, acc, w_scale + kNt, valid_rows * kNt, kNt);
    __bang_mul(acc, acc, rsc_bcast, valid_rows * kNt);
    sync_mv_to_simd();
    __bang_float2bfloat16(bf_tile, acc, valid_rows * kNt);
    sync_simd_to_mv();
    if (valid_rows == 1) {
      __memcpy_async(
          projected + kNt, bf_tile, kNt * sizeof(bfloat16_t), NRAM2NRAM);
    } else {
      __memcpy_async(projected + kNt,
                     bf_tile,
                     kNt * sizeof(bfloat16_t),
                     NRAM2NRAM,
                     kW * sizeof(bfloat16_t),
                     kNt * sizeof(bfloat16_t),
                     valid_rows - 1);
    }
    __sync();

    // Step 2: Epilogue (Q/K RMSNorm + RoPE; Gate/V direct store).
    float* normed = reinterpret_cast<float*>(nr);                      // 96 KB
    float* sq = reinterpret_cast<float*>(nr + 98304);                  // 96 KB
    float* gamma = reinterpret_cast<float*>(nr + 247296);              // 1 KB
    float* reduction = reinterpret_cast<float*>(nr + 248320);          // 512 B
    auto* cosine = reinterpret_cast<bfloat16_t*>(nr + 248832);         // 12 KB
    auto* sine = reinterpret_cast<bfloat16_t*>(nr + 261120);           // 12 KB
    auto* rotated = reinterpret_cast<bfloat16_t*>(nr + 273408);        // 12 KB
    auto* rope_in = reinterpret_cast<bfloat16_t*>(nr + 285696);        // 12 KB
    float* rope_scratch = reinterpret_cast<float*>(nr + 297984);       // 12 KB
    auto* cached_slots = reinterpret_cast<int64_t*>(nr + 310272);      // 768 B
    auto* scatter_offsets = reinterpret_cast<uint64_t*>(nr + 311040);  // 768 B
    auto* scatter_mask = reinterpret_cast<uint8_t*>(nr + 311808);      // 128 B
    float* trans_buf = reinterpret_cast<float*>(nr + 312064);          // 96 KB

    if (head.role <= 1) {
      const float* weights = head.role == 0 ? p.q_gamma : p.k_gamma;
      __memcpy_async(gamma, weights, kW * sizeof(float), GDRAM2NRAM);
      copy_rows_gdram(
          cosine, p.cosine, 0, p.rotary_dim, valid_rows, GDRAM2NRAM);
      copy_rows_gdram(sine, p.sine, 0, p.rotary_dim, valid_rows, GDRAM2NRAM);
      __bang_bfloat162float(normed, projected, valid_rows * kW);
      __bang_mul(sq, normed, normed, valid_rows * kW);
      if (valid_rows >= 32) {
        if (valid_rows < r_pad) {
          __bang_write_value(
              sq + valid_rows * kW, (r_pad - valid_rows) * kW, 0.0f);
          __bang_write_value(
              normed + valid_rows * kW, (r_pad - valid_rows) * kW, 0.0f);
        }
        __bang_transpose(trans_buf, sq, r_pad, kW);
        __bang_sumpool(reduction, trans_buf, r_pad, 1, kW, 1, kW, 1, 1);
        __bang_mul_scalar(reduction, reduction, 1.0f / kW, r_pad);
        __bang_add_scalar(reduction, reduction, p.eps, r_pad);
        __bang_rsqrt(reduction, reduction, r_pad);
        __bang_transpose(trans_buf, normed, r_pad, kW);
        __bang_cycle_mul(trans_buf, trans_buf, reduction, r_pad * kW, r_pad);
        __bang_transpose(normed, trans_buf, kW, r_pad);
        w8a8_sync_io_to_simd();
        __bang_cycle_mul(normed, normed, gamma, valid_rows * kW, kW);
        __bang_float2bfloat16(projected, normed, valid_rows * kW);
      } else {
        w8a8_sync_io_to_simd();
        for (int32_t r = 0; r < valid_rows; ++r) {
          float* vals = normed + r * kW;
          __bang_sumpool(reduction, sq + r * kW, 1, 1, kW, 1, kW, 1, 1);
          __bang_mul_scalar(reduction, reduction, 1.0f / kW, 1);
          __bang_add_scalar(reduction, reduction, p.eps, 1);
          __bang_rsqrt(reduction, reduction, 1);
          __sync_compute();
          __bang_mul_scalar(vals, vals, reduction[0], kW);
          __bang_mul(vals, vals, gamma, kW);
          __bang_float2bfloat16(projected + r * kW, vals, kW);
        }
      }

      const int32_t rotary_half = p.rotary_dim / 2;
      const uint32_t rope_bytes =
          static_cast<uint32_t>(p.rotary_dim) * sizeof(bfloat16_t);
      const uint32_t row_bytes = static_cast<uint32_t>(kW) * sizeof(bfloat16_t);
      auto* signs = reinterpret_cast<bfloat16_t*>(gamma);
      sync_simd_to_mv();
      if (valid_rows == 1) {
        __memcpy_async(rope_in, projected, rope_bytes, NRAM2NRAM);
        __memcpy_async(
            rotated, projected + rotary_half, rope_bytes >> 1, NRAM2NRAM);
        __memcpy_async(
            rotated + rotary_half, projected, rope_bytes >> 1, NRAM2NRAM);
      } else {
        const uint32_t segs = static_cast<uint32_t>(valid_rows - 1);
        __memcpy_async(rope_in,
                       projected,
                       rope_bytes,
                       NRAM2NRAM,
                       rope_bytes,
                       row_bytes,
                       segs);
        __memcpy_async(rotated,
                       projected + rotary_half,
                       rope_bytes >> 1,
                       NRAM2NRAM,
                       rope_bytes,
                       row_bytes,
                       segs);
        __memcpy_async(rotated + rotary_half,
                       projected,
                       rope_bytes >> 1,
                       NRAM2NRAM,
                       rope_bytes,
                       row_bytes,
                       segs);
      }
      __bang_write_value(signs, rotary_half, static_cast<bfloat16_t>(-1.0f));
      __bang_write_value(
          signs + rotary_half, rotary_half, static_cast<bfloat16_t>(1.0f));
      sync_io_mv_to_simd();
      __bang_cycle_mul(
          rotated, rotated, signs, valid_rows * p.rotary_dim, p.rotary_dim);
      apply_rope_final_bf16(rope_in,
                            rope_in,
                            rotated,
                            cosine,
                            sine,
                            rope_scratch,
                            valid_rows * p.rotary_dim);
      sync_simd_to_mv();
      if (valid_rows == 1) {
        __memcpy_async(projected, rope_in, rope_bytes, NRAM2NRAM);
      } else {
        __memcpy_async(projected,
                       rope_in,
                       rope_bytes,
                       NRAM2NRAM,
                       row_bytes,
                       rope_bytes,
                       static_cast<uint32_t>(valid_rows - 1));
      }
      sync_mv_to_io();
    }

    store_slice_output<kW8A8DecodeMaxRows>(p,
                                           head,
                                           0,
                                           kW,
                                           false,
                                           false,
                                           0,
                                           valid_rows,
                                           projected,
                                           cosine,
                                           sine,
                                           rotated,
                                           cached_slots,
                                           scatter_offsets,
                                           scatter_mask);
    __sync();
  } else {
    // ---------------- Indexer BF16 Cluster (width = 128, K = 2048)
    // ----------------
    constexpr int32_t kK = kW8A8DecodeHidden;
    constexpr int32_t kW = 128;
    constexpr int32_t kNt = 64;
    constexpr int32_t kRowBytes = kK * static_cast<int32_t>(sizeof(bfloat16_t));
    constexpr int32_t kWramSlotB = 4 * kRowBytes;  // 16384 B/LT bank
    constexpr int32_t kChunk = 48;

    const int32_t n_idx = p.index_heads + 1;
    const int32_t idx_pos = (cid - qkv_clusters) * 4 + lid;
    const bool active = __is_ipu() && (idx_pos < n_idx);
    const Head head = describe(
        p, active ? static_cast<int64_t>(p.q_heads + p.kv_heads + idx_pos) : 0);

    auto* sram_x = reinterpret_cast<bfloat16_t*>(sr);
    if (__is_mpu()) {
      copy_rows_gdram(sram_x, p.input, 0, kK, valid_rows, GDRAM2SRAM);
      __sync_io();
    } else if (active) {
      const int64_t w_stride_elems = p.index_weight.stride[0];
      const int32_t w_stride_bytes =
          static_cast<int32_t>(w_stride_elems * sizeof(bfloat16_t));
      const int8_t* w_base = reinterpret_cast<const int8_t*>(
          static_cast<const bfloat16_t*>(p.index_weight.data) +
          head.column * w_stride_elems);
      // Dual-IO preload BOTH 256 KB BF16 weight tiles concurrently while MPU
      // stages x!
      w8a8_load_wram_io0(wr, w_base, kNt, kRowBytes, w_stride_bytes);
      w8a8_load_wram_io1(wr + kWramSlotB,
                         w_base + static_cast<int64_t>(kNt) * w_stride_bytes,
                         kNt,
                         kRowBytes,
                         w_stride_bytes);
    }
    __sync_cluster();
    if (!active) {
      return;
    }

    auto* x_bf = reinterpret_cast<bfloat16_t*>(nr);                // 192 KB
    auto* projected = reinterpret_cast<bfloat16_t*>(nr + 196608);  // 24 KB
    float* acc = reinterpret_cast<float*>(nr + 221184);            // 12 KB
    auto* bf_tile = reinterpret_cast<bfloat16_t*>(nr + 233472);    // 6 KB

    const auto* wr0 = reinterpret_cast<const bfloat16_t*>(wr);
    const auto* wr1 = reinterpret_cast<const bfloat16_t*>(wr + kWramSlotB);

    const int32_t c0 = valid_rows <= kChunk ? valid_rows : kChunk;
    __memcpy_async(x_bf, sram_x, c0 * kRowBytes, SRAM2NRAM);
    __sync_move();
    w8a8_sync_io0_to_simd();

    __bang_conv(acc, x_bf, wr0, kK, c0, 1, 1, 1, 1, 1, kNt);
    __bang_float2bfloat16(bf_tile, acc, c0 * kNt);
    sync_simd_to_mv();
    if (c0 == 1) {
      __memcpy_async(projected, bf_tile, kNt * sizeof(bfloat16_t), NRAM2NRAM);
    } else {
      __memcpy_async(projected,
                     bf_tile,
                     kNt * sizeof(bfloat16_t),
                     NRAM2NRAM,
                     kW * sizeof(bfloat16_t),
                     kNt * sizeof(bfloat16_t),
                     c0 - 1);
    }

    w8a8_sync_io1_to_simd();
    __bang_conv(acc, x_bf, wr1, kK, c0, 1, 1, 1, 1, 1, kNt);
    sync_mv_to_simd();
    __bang_float2bfloat16(bf_tile, acc, c0 * kNt);
    sync_simd_to_mv();
    if (c0 == 1) {
      __memcpy_async(
          projected + kNt, bf_tile, kNt * sizeof(bfloat16_t), NRAM2NRAM);
    } else {
      __memcpy_async(projected + kNt,
                     bf_tile,
                     kNt * sizeof(bfloat16_t),
                     NRAM2NRAM,
                     kW * sizeof(bfloat16_t),
                     kNt * sizeof(bfloat16_t),
                     c0 - 1);
    }

    if (valid_rows > kChunk) {
      const int32_t c1 = valid_rows - kChunk;
      __sync_move();
      __memcpy_async(x_bf, sram_x + kChunk * kK, c1 * kRowBytes, SRAM2NRAM);
      __sync_move();

      __bang_conv(acc, x_bf, wr0, kK, c1, 1, 1, 1, 1, 1, kNt);
      __bang_float2bfloat16(bf_tile, acc, c1 * kNt);
      sync_simd_to_mv();
      if (c1 == 1) {
        __memcpy_async(projected + kChunk * kW,
                       bf_tile,
                       kNt * sizeof(bfloat16_t),
                       NRAM2NRAM);
      } else {
        __memcpy_async(projected + kChunk * kW,
                       bf_tile,
                       kNt * sizeof(bfloat16_t),
                       NRAM2NRAM,
                       kW * sizeof(bfloat16_t),
                       kNt * sizeof(bfloat16_t),
                       c1 - 1);
      }

      __bang_conv(acc, x_bf, wr1, kK, c1, 1, 1, 1, 1, 1, kNt);
      sync_mv_to_simd();
      __bang_float2bfloat16(bf_tile, acc, c1 * kNt);
      sync_simd_to_mv();
      if (c1 == 1) {
        __memcpy_async(projected + kChunk * kW + kNt,
                       bf_tile,
                       kNt * sizeof(bfloat16_t),
                       NRAM2NRAM);
      } else {
        __memcpy_async(projected + kChunk * kW + kNt,
                       bf_tile,
                       kNt * sizeof(bfloat16_t),
                       NRAM2NRAM,
                       kW * sizeof(bfloat16_t),
                       kNt * sizeof(bfloat16_t),
                       c1 - 1);
      }
    }
    __sync();

    float* gamma = reinterpret_cast<float*>(nr + 221184);              // 512 B
    float* rope_scratch = reinterpret_cast<float*>(nr + 221696);       // 12 KB
    auto* cosine = reinterpret_cast<bfloat16_t*>(nr + 233984);         // 12 KB
    auto* sine = reinterpret_cast<bfloat16_t*>(nr + 246272);           // 12 KB
    auto* packed_rope = reinterpret_cast<bfloat16_t*>(nr + 258560);    // 24 KB
    auto* cached_slots = reinterpret_cast<int64_t*>(nr + 283136);      // 768 B
    auto* scatter_offsets = reinterpret_cast<uint64_t*>(nr + 283904);  // 768 B
    auto* scatter_mask = reinterpret_cast<uint8_t*>(nr + 284672);      // 128 B

    if constexpr (FuseIndexQuery) {
      if (head.role == 2) {
        for (int32_t off = 0; off < valid_rows; off += 64) {
          const int32_t cn = (off + 64 <= valid_rows) ? 64 : (valid_rows - off);
          prepare_iq_row_major_chunk(
              p, projected + off * kW, nr, gamma, rope_scratch, cn, off);
        }
      }
    }

    store_slice_output<kW8A8DecodeMaxRows>(p,
                                           head,
                                           0,
                                           kW,
                                           head.role == 3,
                                           false,
                                           0,
                                           valid_rows,
                                           projected,
                                           cosine,
                                           sine,
                                           packed_rope,
                                           cached_slots,
                                           scatter_offsets,
                                           scatter_mask);
    __sync();
  }
}

}  // namespace
