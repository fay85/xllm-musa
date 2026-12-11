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
// Shared 4/5-slot WRAM zero-backpressure o_proj epilogue (MLU590 mtp_592,
// Union8). Supports both ks_o==1 (V<=4096, e.g. Qwen4 k_blk=1024) and ks_o==2
// (V=6144, Qwen3.8 k_blk=768). Wave-3 optimizations:
//   - oproj_prefetch_w23_io0(): prefetches W_o[2..3] into upper WRAM slots
//   (2*slot_stride >= 12288)
//     at the VERY START of Phase 2's final wave (100% disjoint from
//     state[0..8192] & k_outer[8192..10304]!), hiding 8-16 MB of W_o behind
//     Phase 2 compute + state_cache stores + __sync_all_ipu()!
//   - Unified single s-loop starting at s_start = w23_prefetched ? 4 : 2 (zero
//   extra code bloat!).
// Track D22 optimizations:
//   - 5-slot WRAM pipeline when 5 * slot_stride <= kBankStride (all V=6144
//   shapes: Q38, Q38-27B, D7168):
//     hoists W_o[4] onto io1 into slot 4 IMMEDIATELY after y_slice (BEFORE
//     sync.pio0.csimd -> dual-port io0+io1 overlap across Phase 2->3 boundary!)
//     and hoists W_o[5] onto io0 right after conv(0)!
//   - Single-shot contiguous SRAM2NRAM reduction for IsT1 / T==1 (1 MV copy + 1
//   sync instead of 4*my_nt)
//     and contiguous 4-partial SRAM2NRAM per tile for T>1.
//   - 4-core row-split load balancing for remainder tiles (tpc % 4 != 0 when T
//   >= 4: Q38 tpc=5,
//     Q38-27B tpc=10, D7168 tpc=14) eliminating 1.5x-2.0x epilogue skew on core
//     0!
#include <bang.h>
#include <cnrt.h>
#include <stdint.h>

namespace gdn_oproj_epi {

constexpr int32_t kBankStride = 32 * 1024;

__mlu_func__ __attribute__((always_inline)) int32_t op_align64(int32_t x) {
  return (x + 63) & ~63;
}

__mlu_func__ __attribute__((always_inline)) void op_sync_cluster_mv() {
  __sync_cluster_wait(0, coreDim, false, true, false, false, true, false);
}

__mlu_func__ __attribute__((always_inline)) void oproj_get_kblk(int32_t V,
                                                                int32_t& k_sub,
                                                                int32_t& k_blk,
                                                                int32_t& ks) {
  k_sub = V / 4;
  if (k_sub <= 1024) {
    k_blk = k_sub;
    ks = 1;
  } else if ((k_sub & 127) == 0 && (k_sub / 2) <= 1024) {
    k_blk = k_sub / 2;
    ks = 2;
  } else {
    k_blk = k_sub;
    ks = 1;
  }
}

__mlu_func__ __attribute__((always_inline)) void
op_ld3d_wram_io0(void* dst, const void* src, int32_t s0) {
  __asm__ volatile(
      "ld.3d.async.wram.gdram.io0 [%[dst]], [%[src]], %[s0], %[d1], 15, %[s0], "
      "0, %[s0], 15, %[s0], 0;\n\t" ::[dst] "r"(dst),
      [src] "r"(src),
      [s0] "r"(s0),
      [d1] "r"(kBankStride)
      : "memory");
}

__mlu_func__ __attribute__((always_inline)) void
op_ld3d_wram_io1(void* dst, const void* src, int32_t s0) {
  __asm__ volatile(
      "ld.3d.async.wram.gdram.io1 [%[dst]], [%[src]], %[s0], %[d1], 15, %[s0], "
      "0, %[s0], 15, %[s0], 0;\n\t" ::[dst] "r"(dst),
      [src] "r"(src),
      [s0] "r"(s0),
      [d1] "r"(kBankStride)
      : "memory");
}

__mlu_func__ __attribute__((always_inline)) void
op_load_tile64_io0(char* wram_slot, const bfloat16_t* src_64xk, int32_t k_len) {
  op_ld3d_wram_io0(wram_slot, src_64xk, 4 * k_len * 2);
}

__mlu_func__ __attribute__((always_inline)) void
op_load_tile64_io1(char* wram_slot, const bfloat16_t* src_64xk, int32_t k_len) {
  op_ld3d_wram_io1(wram_slot, src_64xk, 4 * k_len * 2);
}

__mlu_func__ __attribute__((always_inline)) void op_ld3d_rm_io0(void* dst,
                                                                const void* src,
                                                                int32_t s0,
                                                                int32_t vb,
                                                                int32_t rvb) {
  __asm__ volatile(
      "ld.3d.async.wram.gdram.io0 [%[dst]], [%[src]], %[s0], %[s0], 3, %[bs], "
      "15, %[vb], 3, %[rvb], 15;\n\t" ::[dst] "r"(dst),
      [src] "r"(src),
      [s0] "r"(s0),
      [bs] "r"(kBankStride),
      [vb] "r"(vb),
      [rvb] "r"(rvb)
      : "memory");
}

__mlu_func__ __attribute__((always_inline)) void op_ld3d_rm_io1(void* dst,
                                                                const void* src,
                                                                int32_t s0,
                                                                int32_t vb,
                                                                int32_t rvb) {
  __asm__ volatile(
      "ld.3d.async.wram.gdram.io1 [%[dst]], [%[src]], %[s0], %[s0], 3, %[bs], "
      "15, %[vb], 3, %[rvb], 15;\n\t" ::[dst] "r"(dst),
      [src] "r"(src),
      [s0] "r"(s0),
      [bs] "r"(kBankStride),
      [vb] "r"(vb),
      [rvb] "r"(rvb)
      : "memory");
}

template <bool AllowRaw>
__mlu_func__ __attribute__((always_inline)) void op_load_step_io0(
    char* wram_slot,
    const bfloat16_t* w_o_packed,
    const bfloat16_t* w_o_rm,
    int32_t s,
    int32_t cid,
    int32_t lid,
    int32_t tid,
    int32_t tiles_per_cluster,
    int32_t V,
    int32_t k_sub,
    int32_t k_blk,
    int32_t ks) {
  if constexpr (AllowRaw) {
    if (w_o_packed == nullptr) {
      const int32_t tile_i = (ks == 1) ? s : (s >> 1);
      const int32_t k_i = (ks == 1) ? 0 : (s & 1);
      const bfloat16_t* src =
          w_o_rm +
          static_cast<int64_t>((cid * tiles_per_cluster + tile_i) * 64) * V +
          lid * k_sub + k_i * k_blk;
      op_ld3d_rm_io0(wram_slot, src, k_blk * 2, V * 2, 4 * V * 2);
      return;
    }
  }
  const int64_t step_elems = static_cast<int64_t>(64) * k_blk;
  op_load_tile64_io0(
      wram_slot,
      w_o_packed + (static_cast<int64_t>(s) * 32 + tid) * step_elems,
      k_blk);
}

template <bool AllowRaw>
__mlu_func__ __attribute__((always_inline)) void op_load_step_io1(
    char* wram_slot,
    const bfloat16_t* w_o_packed,
    const bfloat16_t* w_o_rm,
    int32_t s,
    int32_t cid,
    int32_t lid,
    int32_t tid,
    int32_t tiles_per_cluster,
    int32_t V,
    int32_t k_sub,
    int32_t k_blk,
    int32_t ks) {
  if constexpr (AllowRaw) {
    if (w_o_packed == nullptr) {
      const int32_t tile_i = (ks == 1) ? s : (s >> 1);
      const int32_t k_i = (ks == 1) ? 0 : (s & 1);
      const bfloat16_t* src =
          w_o_rm +
          static_cast<int64_t>((cid * tiles_per_cluster + tile_i) * 64) * V +
          lid * k_sub + k_i * k_blk;
      op_ld3d_rm_io1(wram_slot, src, k_blk * 2, V * 2, 4 * V * 2);
      return;
    }
  }
  const int64_t step_elems = static_cast<int64_t>(64) * k_blk;
  op_load_tile64_io1(
      wram_slot,
      w_o_packed + (static_cast<int64_t>(s) * 32 + tid) * step_elems,
      k_blk);
}

__mlu_func__ __attribute__((always_inline)) void op_store_2d_io1(
    void* dst,
    const void* src,
    uint32_t size,
    uint32_t dst_stride,
    uint32_t src_stride,
    uint32_t segnum) {
  if (segnum == 0) {
    __asm__ volatile(
        "st.async.gdram.nram.io1 [%[dst]], [%[src]], %[sz];\n\t" ::[dst] "r"(
            dst),
        [src] "r"(src),
        [sz] "r"(size)
        : "memory");
  } else {
    __asm__ volatile(
        "st.stride.async.gdram.nram.io1 [%[dst]], [%[src]], %[size], "
        "%[dststride], "
        "%[srcstride], %[seg];\n\t" ::[dst] "r"(dst),
        [src] "r"(src),
        [size] "r"(size),
        [dststride] "r"(dst_stride),
        [srcstride] "r"(src_stride),
        [seg] "r"(segnum)
        : "memory");
  }
}

// Check if W_o[2..3] fit cleanly in upper WRAM (offset >= 12288 per LT bank,
// disjoint from h1 state[0..8192] and k_outer[8192..10304])!
__mlu_func__ __attribute__((always_inline)) bool oproj_can_prefetch_w23(
    int32_t D,
    int32_t V) {
  int32_t k_sub, k_blk, ks;
  oproj_get_kblk(V, k_sub, k_blk, ks);
  const int32_t slot_str = 4 * k_blk * 2;
  const int32_t total_steps = ((D / 64) / 8) * ks;
  return (2 * slot_str >= 12288) && (slot_str <= 8192) && (total_steps >= 4);
}

// Prefetch W_o[step 2] and W_o[step 3] onto io0 into upper WRAM slots [2..3]
// right at the START of Phase 2's final wave (when io0 becomes 100% idle for
// the entire rest of Phase 2!).
template <bool AllowRaw = false>
__mlu_func__ __attribute__((always_inline)) void oproj_prefetch_w23_io0(
    char* wram_reuse,
    const bfloat16_t* w_o_packed,
    int32_t D,
    int32_t V,
    const bfloat16_t* w_o_rm = nullptr) {
  int32_t k_sub, k_blk, ks;
  oproj_get_kblk(V, k_sub, k_blk, ks);
  const int32_t cid_o = clusterId;
  const int32_t lid_o = coreId;
  const int32_t tid_o = cid_o * 4 + lid_o;
  const int32_t tpc_o = (D / 64) / 8;
  const int32_t slot_str = 4 * k_blk * 2;
  op_load_step_io0<AllowRaw>(wram_reuse + 2 * slot_str,
                             w_o_packed,
                             w_o_rm,
                             2,
                             cid_o,
                             lid_o,
                             tid_o,
                             tpc_o,
                             V,
                             k_sub,
                             k_blk,
                             ks);
  op_load_step_io0<AllowRaw>(wram_reuse + 3 * slot_str,
                             w_o_packed,
                             w_o_rm,
                             3,
                             cid_o,
                             lid_o,
                             tid_o,
                             tpc_o,
                             V,
                             k_sub,
                             k_blk,
                             ks);
}

// Same as oproj_prefetch_w23_io0 but with sync.psimd.cio0 barrier before
// loading into slots [2..3].
template <bool AllowRaw = false>
__mlu_func__ __attribute__((always_inline)) void oproj_prefetch_w23_io0_sync(
    char* wram_reuse,
    const bfloat16_t* w_o_packed,
    int32_t D,
    int32_t V,
    const bfloat16_t* w_o_rm = nullptr) {
  __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
  oproj_prefetch_w23_io0<AllowRaw>(wram_reuse, w_o_packed, D, V, w_o_rm);
}

// Prefetch W_o[step 0] (and W_o[step 1] when 4-slot fits) onto io0 BEFORE final
// state store + barrier!
template <bool AllowRaw = false>
__mlu_func__ __attribute__((always_inline)) void oproj_prefetch_w01_io0(
    char* wram_reuse,
    const bfloat16_t* w_o_packed,
    int32_t D,
    int32_t V,
    const bfloat16_t* w_o_rm = nullptr) {
  int32_t k_sub, k_blk, ks;
  oproj_get_kblk(V, k_sub, k_blk, ks);
  const int32_t cid_o = clusterId;
  const int32_t lid_o = coreId;
  const int32_t tid_o = cid_o * 4 + lid_o;
  const int32_t tpc_o = (D / 64) / 8;
  const int32_t total_steps = tpc_o * ks;
  const int32_t slot_str = 4 * k_blk * 2;
  __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
  op_load_step_io0<AllowRaw>(wram_reuse + 0 * slot_str,
                             w_o_packed,
                             w_o_rm,
                             0,
                             cid_o,
                             lid_o,
                             tid_o,
                             tpc_o,
                             V,
                             k_sub,
                             k_blk,
                             ks);
  if (slot_str <= 8192 && total_steps >= 2) {
    op_load_step_io0<AllowRaw>(wram_reuse + 1 * slot_str,
                               w_o_packed,
                               w_o_rm,
                               1,
                               cid_o,
                               lid_o,
                               tid_o,
                               tpc_o,
                               V,
                               k_sub,
                               k_blk,
                               ks);
  }
}

// Inline fused o_proj epilogue reusing caller's SRAM (sram_part), NRAM
// (nram_reuse), WRAM (wram_reuse).
template <bool IsT1 = false,
          bool AssumePrefetchedTwo = false,
          bool AssumeW23 = false,
          bool AllowRaw = false>
__mlu_func__ __attribute__((always_inline)) void run_fused_oproj_epilogue(
    bfloat16_t* __restrict__ out_final,
    const bfloat16_t* __restrict__ y_ws,
    const bfloat16_t* __restrict__ w_o_packed,
    float* sram_part,
    char* nram_reuse,
    char* wram_reuse,
    int32_t T_arg,
    int32_t D,
    int32_t V,
    bool tile0_prefetched,
    bool w23_prefetched = false,
    const bfloat16_t* __restrict__ w_o_rm = nullptr) {
  const int32_t T = IsT1 ? 1 : T_arg;
  const int32_t cid = clusterId;
  const int32_t lid = coreId;
  const int32_t tid = cid * 4 + lid;
  int32_t k_sub, k_blk, ks;
  oproj_get_kblk(V, k_sub, k_blk, ks);
  const int32_t tiles_per_cluster = (D / 64) / 8;
  const int32_t total_steps = tiles_per_cluster * ks;
  const int32_t slot_stride = 4 * k_blk * 2;
  const int32_t part_elems = T * 64;
  const int32_t n_slots = (slot_stride <= 8192) ? 4 : 2;

  auto load_s_io0 = [&](char* dst, int32_t s_idx) {
    op_load_step_io0<AllowRaw>(dst,
                               w_o_packed,
                               w_o_rm,
                               s_idx,
                               cid,
                               lid,
                               tid,
                               tiles_per_cluster,
                               V,
                               k_sub,
                               k_blk,
                               ks);
  };
  auto load_s_io1 = [&](char* dst, int32_t s_idx) {
    op_load_step_io1<AllowRaw>(dst,
                               w_o_packed,
                               w_o_rm,
                               s_idx,
                               cid,
                               lid,
                               tid,
                               tiles_per_cluster,
                               V,
                               k_sub,
                               k_blk,
                               ks);
  };

  if (__is_ipu()) {
    const int32_t y_bytes = op_align64(T * k_sub * 2);
    const int32_t acc_bytes = op_align64(part_elems * 4);
    bfloat16_t* y_slice = reinterpret_cast<bfloat16_t*>(nram_reuse);
    float* acc[2] = {
        reinterpret_cast<float*>(nram_reuse + y_bytes),
        reinterpret_cast<float*>(nram_reuse + y_bytes + acc_bytes)};

    const bool prefetched_two =
        AssumePrefetchedTwo
            ? true
            : (tile0_prefetched && (n_slots == 4) && (total_steps >= 2));

    if constexpr (!AssumePrefetchedTwo) {
      if (!tile0_prefetched) {
        load_s_io0(wram_reuse + 0 * slot_stride, 0);
      }
    }

    // Load y_slice on io1 (io0 is already busy streaming W_o!)
    if constexpr (IsT1) {
      __memcpy_io1_async(y_slice,
                         y_ws + lid * k_sub,
                         static_cast<size_t>(k_sub) * 2,
                         GDRAM2NRAM);
    } else if (T == 1) {
      __memcpy_io1_async(y_slice,
                         y_ws + lid * k_sub,
                         static_cast<size_t>(k_sub) * 2,
                         GDRAM2NRAM);
    } else if (ks == 1) {
      __memcpy_io1_async(y_slice,
                         y_ws + lid * k_sub,
                         static_cast<size_t>(k_sub) * 2,
                         GDRAM2NRAM,
                         static_cast<size_t>(k_sub) * 2,
                         static_cast<size_t>(V) * 2,
                         T - 1);
    } else {
      for (int32_t ki = 0; ki < ks; ++ki) {
        __memcpy_io1_async(y_slice + static_cast<int64_t>(ki) * T * k_blk,
                           y_ws + lid * k_sub + ki * k_blk,
                           static_cast<size_t>(k_blk) * 2,
                           GDRAM2NRAM,
                           static_cast<size_t>(k_blk) * 2,
                           static_cast<size_t>(V) * 2,
                           T - 1);
      }
    }
    __asm__ volatile("sync.pio1.csimd;\n\t" ::: "memory");

    if (prefetched_two) {
      // Unified compact single-loop 4/5-slot WRAM pipeline (zero code bloat!).
      const bool has_w23 = AssumeW23 ? true : w23_prefetched;
      const bool use_5slot =
          has_w23 && (5 * slot_stride <= kBankStride) && (total_steps >= 5);
      if (use_5slot) {
        // Slot 4 ([4*slot_stride .. 5*slot_stride)) is 100% free! Launch W_o[4]
        // on io1 IMMEDIATELY before sync.pio0.csimd to overlap dual-port io1
        // with W_o[0..1] tail on io0!
        load_s_io1(wram_reuse + 4 * slot_stride, 4);
        __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
      } else if (has_w23) {
        __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
      } else {
        if (total_steps > 2) {
          load_s_io1(wram_reuse + 2 * slot_stride, 2);
        }
        __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
        if (total_steps > 3) {
          load_s_io0(wram_reuse + 3 * slot_stride, 3);
        }
      }
      const int32_t wait_start = has_w23 ? 4 : 2;
      const int32_t ring_n = use_5slot ? 5 : 4;
      const int32_t ring_max = ring_n - 1;
      int32_t slot = 0;
      int32_t nxt_slot = 2;
#pragma clang loop unroll(disable)
      for (int32_t s = 0; s < total_steps; ++s) {
        const int32_t ch = s & 1;  // even s -> io1, odd s -> io0
        const int32_t tile_i = (ks == 1) ? s : (s >> 1);
        const int32_t k_i = (ks == 1) ? 0 : (s & 1);
        const int32_t ab = tile_i & 1;

        if (s >= wait_start) {
          if (ch == 0)
            __asm__ volatile("sync.pio1.csimd;\n\t" ::: "memory");
          else
            __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
          if (s + 2 < total_steps) {
            if (ch == 0)
              load_s_io1(wram_reuse + nxt_slot * slot_stride, s + 2);
            else
              load_s_io0(wram_reuse + nxt_slot * slot_stride, s + 2);
          }
        }

        if (k_i == 0 && tile_i >= 2) {
          __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
        }

        bfloat16_t* y_cur = y_slice + static_cast<int64_t>(k_i) * T * k_blk;
        bfloat16_t* w_cur =
            reinterpret_cast<bfloat16_t*>(wram_reuse + slot * slot_stride);
        if (k_i == 0) {
          __bang_conv(acc[ab], y_cur, w_cur, k_blk, T, 1, 1, 1, 1, 1, 64);
        } else {
          __bang_conv_partial(
              acc[ab], y_cur, w_cur, acc[ab], k_blk, T, 1, 1, 1, 1, 1, 64);
        }

        if (s + ring_n < total_steps) {
          // For ring_n==4, next writer to `slot` is s+4 (same ch: 0->io1,
          // 1->io0). For ring_n==5, next writer to `slot` is s+5 (opposite ch:
          // 0->io0, 1->io1).
          const bool rel_io0 = use_5slot ? (ch == 0) : (ch != 0);
          if (rel_io0)
            __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
          else
            __asm__ volatile("sync.psimd.cio1;\n\t" ::: "memory");
          if (use_5slot) {
            if (s == 0) {
              load_s_io0(wram_reuse + 0 * slot_stride, 5);
            }
          } else if (has_w23 && s < 2) {
            if (ch == 0)
              load_s_io1(wram_reuse + slot * slot_stride, s + 4);
            else
              load_s_io0(wram_reuse + slot * slot_stride, s + 4);
          }
        }

        if (k_i == ks - 1) {
          __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
          __memcpy_async(
              sram_part + static_cast<int64_t>(tile_i * 4 + lid) * part_elems,
              acc[ab],
              static_cast<size_t>(part_elems) * 4,
              NRAM2SRAM);
        }
        slot = (slot == ring_max) ? 0 : (slot + 1);
        nxt_slot = (nxt_slot == ring_max) ? 0 : (nxt_slot + 1);
      }
    } else if constexpr (!AssumePrefetchedTwo) {
      if (total_steps > 1) {
        load_s_io1(wram_reuse + 1 * slot_stride, 1);
      }
#pragma clang loop unroll(disable)
      for (int32_t s = 0; s < total_steps; ++s) {
        const int32_t slot = (n_slots == 4) ? (s & 3) : (s & 1);
        const int32_t ch = s & 1;  // 0 -> io0, 1 -> io1
        const int32_t tile_i = (ks == 1) ? s : (s >> 1);
        const int32_t k_i = (ks == 1) ? 0 : (s & 1);
        const int32_t ab = tile_i & 1;

        if (ch == 0)
          __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
        else
          __asm__ volatile("sync.pio1.csimd;\n\t" ::: "memory");

        if (n_slots == 4 && (s + 2 < total_steps)) {
          const int32_t nxt_slot = (s + 2) & 3;
          if (ch == 0)
            load_s_io0(wram_reuse + nxt_slot * slot_stride, s + 2);
          else
            load_s_io1(wram_reuse + nxt_slot * slot_stride, s + 2);
        }

        if (k_i == 0 && tile_i >= 2) {
          __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
        }

        bfloat16_t* y_cur = y_slice + static_cast<int64_t>(k_i) * T * k_blk;
        bfloat16_t* w_cur =
            reinterpret_cast<bfloat16_t*>(wram_reuse + slot * slot_stride);
        if (k_i == 0) {
          __bang_conv(acc[ab], y_cur, w_cur, k_blk, T, 1, 1, 1, 1, 1, 64);
        } else {
          __bang_conv_partial(
              acc[ab], y_cur, w_cur, acc[ab], k_blk, T, 1, 1, 1, 1, 1, 64);
        }

        if (n_slots == 4) {
          if (s + 4 < total_steps) {
            if (ch == 0)
              __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
            else
              __asm__ volatile("sync.psimd.cio1;\n\t" ::: "memory");
          }
        } else if (s + 2 < total_steps) {
          if (ch == 0) {
            __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
            load_s_io0(wram_reuse + 0 * slot_stride, s + 2);
          } else {
            __asm__ volatile("sync.psimd.cio1;\n\t" ::: "memory");
            load_s_io1(wram_reuse + 1 * slot_stride, s + 2);
          }
        }

        if (k_i == ks - 1) {
          __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
          __memcpy_async(
              sram_part + static_cast<int64_t>(tile_i * 4 + lid) * part_elems,
              acc[ab],
              static_cast<size_t>(part_elems) * 4,
              NRAM2SRAM);
        }
      }
    }
    op_sync_cluster_mv();

    const int32_t cluster_col_base = cid * tiles_per_cluster * 64;
    const int32_t base_t = tiles_per_cluster / 4;
    const int32_t rem_t = tiles_per_cluster % 4;
    auto run_epilogue_t1 = [&]() {
      const int32_t my_t0 = lid * base_t + (lid < rem_t ? lid : rem_t);
      const int32_t my_nt = base_t + (lid < rem_t ? 1 : 0);
      if (my_nt > 0) {
        // All my_nt tiles x 4 core partials are contiguous in SRAM (my_nt *
        // 1024 bytes): load ALL in 1 single SRAM2NRAM + 1 single sync.pmv.csimd
        // (zero intra-loop barriers!).
        float* p_all = reinterpret_cast<float*>(nram_reuse);
        bfloat16_t* bf_pack =
            reinterpret_cast<bfloat16_t*>(nram_reuse + my_nt * 1024);
        __memcpy_async(p_all,
                       sram_part + static_cast<int64_t>(my_t0) * 256,
                       static_cast<size_t>(my_nt) * 1024,
                       SRAM2NRAM);
        __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
#pragma clang loop unroll(disable)
        for (int32_t i = 0; i < my_nt; ++i) {
          float* q0 = p_all + i * 256;
          __bang_add(q0, q0, q0 + 64, 64);
          __bang_add(q0 + 128, q0 + 128, q0 + 192, 64);
          __bang_add(q0, q0, q0 + 128, 64);
          __bang_float2bfloat16_rn(bf_pack + i * 64, q0, 64);
        }
        __asm__ volatile("sync.psimd.cio1;\n\t" ::: "memory");
        op_store_2d_io1(out_final + cluster_col_base + my_t0 * 64,
                        bf_pack,
                        static_cast<uint32_t>(my_nt * 64 * 2),
                        0,
                        0,
                        0);
      }
    };
    if constexpr (IsT1) {
      run_epilogue_t1();
    } else if (T == 1) {
      run_epilogue_t1();
    } else {
      // part_elems = T * 64 -> part_elems * 4 = T * 256 is always 64-byte
      // aligned!
      const int32_t f_bytes = part_elems * 4;
      const int32_t bf_bytes = op_align64(part_elems * 2);
      const int32_t grp_bytes = 4 * f_bytes;
      float* p_base[2] = {reinterpret_cast<float*>(nram_reuse),
                          reinterpret_cast<float*>(nram_reuse + grp_bytes)};
      bfloat16_t* bf_out[2] = {
          reinterpret_cast<bfloat16_t*>(nram_reuse + 2 * grp_bytes),
          reinterpret_cast<bfloat16_t*>(nram_reuse + 2 * grp_bytes + bf_bytes)};

      const bool split_rem = (rem_t > 0) && (T >= 4);
      const int32_t full_t0 =
          split_rem ? (lid * base_t)
                    : (lid * base_t + (lid < rem_t ? lid : rem_t));
      const int32_t full_nt =
          split_rem ? base_t : (base_t + (lid < rem_t ? 1 : 0));
      const int32_t total_iters = split_rem ? (base_t + rem_t) : full_nt;

      const int32_t r_base = T / 4;
      const int32_t r_rem = T % 4;
      const int32_t my_r0 = lid * r_base + (lid < r_rem ? lid : r_rem);
      const int32_t my_nr = r_base + (lid < r_rem ? 1 : 0);
      const int32_t sub_elems = my_nr * 64;

      auto load_iter = [&](int32_t slot, int32_t iter) {
        float* q0 = p_base[slot];
        if (iter < full_nt) {
          const int32_t ti = full_t0 + iter;
          const float* base =
              sram_part + static_cast<int64_t>(ti * 4) * part_elems;
          // All 4 core partials are contiguous in SRAM (4 * part_elems * 4
          // bytes)!
          __memcpy_async(q0, base, static_cast<size_t>(grp_bytes), SRAM2NRAM);
        } else {
          const int32_t ti = 4 * base_t + (iter - full_nt);
          const float* base = sram_part +
                              static_cast<int64_t>(ti * 4) * part_elems +
                              my_r0 * 64;
          // 1 single 2D strided SRAM2NRAM loads rows [my_r0 .. my_r0 + my_nr)
          // from all 4 core partials!
          __memcpy_async(q0,
                         base,
                         static_cast<size_t>(sub_elems) * 4,
                         SRAM2NRAM,
                         static_cast<size_t>(sub_elems) * 4,
                         static_cast<size_t>(f_bytes),
                         3);
        }
      };

      if (total_iters > 0) {
        load_iter(0, 0);
#pragma clang loop unroll(disable)
        for (int32_t i = 0; i < total_iters; ++i) {
          const int32_t slot = i & 1;
          __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
          if (i + 1 < total_iters) {
            if (i >= 1) {
              __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
            }
            load_iter(slot ^ 1, i + 1);
          }
          const bool is_full = (i < full_nt);
          const int32_t elems = is_full ? part_elems : sub_elems;
          const int32_t ti =
              is_full ? (full_t0 + i) : (4 * base_t + (i - full_nt));
          const int32_t r0 = is_full ? 0 : my_r0;
          const int32_t nr = is_full ? T : my_nr;

          float* q0 = p_base[slot];
          float* q1 = q0 + elems;
          float* q2 = q0 + 2 * elems;
          float* q3 = q0 + 3 * elems;
          __bang_add(q0, q0, q1, elems);
          __bang_add(q2, q2, q3, elems);
          __bang_add(q0, q0, q2, elems);

          bfloat16_t* cur_bf = bf_out[slot];
          if (i >= 2) {
            __asm__ volatile("sync.pio1.csimd;\n\t" ::: "memory");
          }
          __bang_float2bfloat16_rn(cur_bf, q0, elems);
          __asm__ volatile("sync.psimd.cio1;\n\t" ::: "memory");
          op_store_2d_io1(out_final + static_cast<int64_t>(r0) * D +
                              cluster_col_base + ti * 64,
                          cur_bf,
                          64 * 2,
                          static_cast<uint32_t>(D * 2),
                          64 * 2,
                          static_cast<uint32_t>(nr - 1));
        }
      }
    }
  }
}

}  // namespace gdn_oproj_epi
