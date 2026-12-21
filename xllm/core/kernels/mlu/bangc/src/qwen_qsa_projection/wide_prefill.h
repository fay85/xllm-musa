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

// Licensed under the Apache License, Version 2.0.
// Included inside the device translation unit's private namespace.
// Source IO geometry retained from v004. Each stage owns separate SRAM;
// the previous iteration's cluster barrier protects its next overwrite.
template <int32_t Rows, int32_t KTile>
__mlu_func__ void load_wide_stage(bfloat16_t* shared_input,
                                  bfloat16_t* shared_weight,
                                  const QsaProjectionParams& p,
                                  int64_t first_row,
                                  int64_t first_head,
                                  int64_t heads,
                                  int64_t offset) {
  const int32_t shared_rows = static_cast<int32_t>(
      std::min<int64_t>(int64_t{Rows} * coreDim, p.rows - first_row));
  __memcpy_async(shared_input,
                 static_cast<const bfloat16_t*>(p.input.data) +
                     first_row * p.input.stride[0] + offset,
                 KTile * sizeof(bfloat16_t),
                 GDRAM2SRAM,
                 KTile * sizeof(bfloat16_t),
                 p.input.stride[0] * sizeof(bfloat16_t),
                 shared_rows - 1);
  const int32_t copies = 1;
  for (int32_t member = 0; member < copies; ++member) {
    const int64_t selected = first_head + member;
    if (selected >= heads) continue;
    const Head load = describe(p, selected);
    const View weight = weight_for_head(p, load);
    __memcpy_async(shared_weight + member * kMaxDim * KTile,
                   static_cast<const bfloat16_t*>(weight.data) +
                       load.column * weight.stride[0] + offset,
                   KTile * sizeof(bfloat16_t),
                   GDRAM2SRAM,
                   KTile * sizeof(bfloat16_t),
                   weight.stride[0] * sizeof(bfloat16_t),
                   load.width - 1);
  }
}

// All private-stage consumers begin after the preceding cluster barrier.
template <int32_t KTile>
__mlu_func__ void load_private_stage(bfloat16_t* input,
                                     bfloat16_t* filters,
                                     const bfloat16_t* shared_input,
                                     const bfloat16_t* shared_weight,
                                     int64_t input_row,
                                     int32_t local_rows,
                                     int32_t width) {
  __memcpy_async(input,
                 shared_input + input_row * KTile,
                 local_rows * KTile * sizeof(bfloat16_t),
                 SRAM2NRAM);
  __bang_load_matrix_async(filters,
                           shared_weight,
                           SRAM2WRAM,
                           width,
                           KTile,
                           KTile * sizeof(bfloat16_t));
}

__mlu_func__ void store_cache_rows(bfloat16_t* destination,
                                   const bfloat16_t* source,
                                   int32_t width,
                                   uint32_t destination_stride,
                                   int32_t rows) {
  const uint32_t row_bytes = width * sizeof(bfloat16_t);
  if (rows == 1) {
    __memcpy_async(destination, source, row_bytes, NRAM2GDRAM);
  } else {
    __memcpy_async(destination,
                   source,
                   row_bytes,
                   NRAM2GDRAM,
                   destination_stride,
                   row_bytes,
                   rows - 1);
  }
}

template <int32_t Rows, int32_t KTile, int32_t CoreCapacity, int32_t Branch = 0>
__mlu_global__ void projection_prepare_device_wide(QsaProjectionParams p,
                                                   int64_t jobs,
                                                   int64_t heads) {
  constexpr int32_t kKTile = KTile;
  constexpr bool HeadParallel = false;
  constexpr int32_t kSharedHeads = 1;
  constexpr int32_t kSharedRows = Rows * CoreCapacity;
  constexpr int32_t kRopeCapacity = Rows * kMaxDim / 2;
  __mlu_shared__ bfloat16_t shared_weight[2 * kSharedHeads * kMaxDim * kKTile]
      __attribute__((aligned(128)));
  __mlu_shared__ bfloat16_t shared_input[2 * kSharedRows * kKTile]
      __attribute__((aligned(128)));
  // GEMM: A=input staging, B=accum. Epilogue reuses both only after GEMM
  // consumers finish. The two float planes bound NRAM independently of dtype.
  __nram__ float rope_scratch[kRopeScratchPlanes * kRopeChunkElements]
      __attribute__((aligned(128)));
  __nram__ float workspace_a[Rows * kMaxDim] __attribute__((aligned(128)));
  __nram__ float workspace_b[Rows * kMaxDim] __attribute__((aligned(128)));
  auto* input = reinterpret_cast<bfloat16_t*>(workspace_a);
  auto* projected = reinterpret_cast<bfloat16_t*>(workspace_a);
  auto* accum = workspace_b;
  auto* normed = workspace_a;
  __wram__ bfloat16_t filters[2 * kMaxDim * kKTile]
      __attribute__((aligned(128)));
  __nram__ float gamma[kMaxDim] __attribute__((aligned(128)));
  __nram__ float squares[kMaxDim] __attribute__((aligned(128)));
  __nram__ float reduction[Rows] __attribute__((aligned(128)));
  __nram__ int64_t cached_slots[Rows] __attribute__((aligned(128)));
  auto* cosine = reinterpret_cast<bfloat16_t*>(workspace_b) + kRopeCapacity;
  auto* sine = cosine + kRopeCapacity;
  auto* rotated = sine + kRopeCapacity;
  // Matrix load spreads one tile across every WRAM group. The second tile
  // starts in each group's free half, not after its dense tensor byte count.
  const int64_t weight_stage_elements =
      int64_t{kMaxDim} * kKTile / __wram_num__;
  const int64_t head_sets = Branch == 1 ? 3 : (Branch == 2 ? heads - 3 : heads);
  const int64_t row_span = HeadParallel ? Rows : int64_t{Rows} * coreDim;
  for (int64_t job = taskIdY; job < jobs; job += taskDimY) {
    const int64_t first_row = (job / head_sets) * row_span;
    // CP carries only K, raw index K and V. Preserve describe() IDs
    // for both the weight loader and the corresponding output epilogue.
    const int64_t local = job % head_sets;
    int64_t first_head = local;
    if constexpr (Branch == 1) {
      first_head = local == 0   ? p.q_heads
                   : local == 1 ? p.q_heads + 1 + p.index_heads
                                : heads - 1;
    } else if constexpr (Branch == 2) {
      first_head += (local >= p.q_heads) + (local >= p.q_heads + p.index_heads);
    }
    const int64_t head_id = first_head + (HeadParallel ? coreId : 0);
    // Full cluster tiles keep Rows/core. Spread the final span over all cores,
    // aligning each quota for the matrix path without exceeding private
    // scratch.
    constexpr int32_t kRowQuantum = 64;
    const int64_t active_span = std::min<int64_t>(row_span, p.rows - first_row);
    const int64_t fair_rows = (active_span + coreDim - 1) / coreDim;
    const int64_t core_rows =
        HeadParallel
            ? Rows
            : std::min<int64_t>(
                  Rows,
                  ((fair_rows + kRowQuantum - 1) / kRowQuantum) * kRowQuantum);
    const int64_t row_start =
        first_row + (HeadParallel ? 0 : int64_t{coreId} * core_rows);
    const int32_t local_rows = static_cast<int32_t>(
        std::max<int64_t>(0, std::min<int64_t>(core_rows, p.rows - row_start)));
    const bool live = __is_ipu() && head_id < heads && local_rows > 0;
    const Head head = describe(p, head_id < heads ? head_id : 0);
    if (__is_mpu()) {
      load_wide_stage<Rows, KTile>(
          shared_input, shared_weight, p, first_row, first_head, heads, 0);
    }
    __sync_cluster();  // SRAM stage0 IO -> private stage0 Move.
    const int64_t input_row = HeadParallel ? 0 : int64_t{coreId} * core_rows;
    const int64_t weight_head = HeadParallel ? coreId : 0;
    if (live) {
      load_private_stage<kKTile>(input,
                                 filters,
                                 shared_input,
                                 shared_weight + weight_head * kMaxDim * kKTile,
                                 input_row,
                                 local_rows,
                                 head.width);
    }
    if (__is_mpu() && kKTile < p.hidden) {
      load_wide_stage<Rows, KTile>(
          shared_input + kSharedRows * kKTile,
          shared_weight + kSharedHeads * kMaxDim * kKTile,
          p,
          first_row,
          first_head,
          heads,
          kKTile);
    }
    __sync_cluster();  // Private stage0 and SRAM stage1 ready.
    for (int64_t offset = 0; offset < p.hidden; offset += kKTile) {
      const int32_t stage = (offset / kKTile) % 2;
      const int32_t next = 1 - stage;
      // SRAM stage k was consumed before this iteration's entry barrier;
      // Compute(k) reads its private copy, so MPU can overwrite SRAM(k+2).
      if (__is_mpu() && offset + 2 * kKTile < p.hidden) {
        load_wide_stage<Rows, KTile>(
            shared_input + stage * kSharedRows * kKTile,
            shared_weight + stage * kSharedHeads * kMaxDim * kKTile,
            p,
            first_row,
            first_head,
            heads,
            offset + 2 * kKTile);
      }
      if (live) {
        auto* current_input = input + stage * Rows * kKTile;
        auto* current_filters = filters + stage * weight_stage_elements;
        if (offset == 0) {
          __bang_conv(accum,
                      current_input,
                      current_filters,
                      kKTile,
                      local_rows,
                      1,
                      1,
                      1,
                      1,
                      1,
                      head.width);
        } else {
          __bang_conv_partial(accum,
                              current_input,
                              current_filters,
                              accum,
                              kKTile,
                              local_rows,
                              1,
                              1,
                              1,
                              1,
                              1,
                              head.width);
        }
        if (offset + kKTile < p.hidden) {
          load_private_stage<kKTile>(
              input + next * Rows * kKTile,
              filters + next * weight_stage_elements,
              shared_input + next * kSharedRows * kKTile,
              shared_weight +
                  (next * kSharedHeads + weight_head) * kMaxDim * kKTile,
              input_row,
              local_rows,
              head.width);
        }
      }
      // Close CP(k), MV(k+1), IO(k+2). This protects both private and SRAM
      // ping/pong WAR, and releases all inputs to next iteration's Compute.
      __sync_cluster();
    }
    if (live) {
      __bang_float2bfloat16(projected, accum, local_rows * head.width);
      if (head.role <= 1 || (head.role == 2 && p.prepare_index_query)) {
        const float* weights = head.role == 0
                                   ? p.q_gamma
                                   : (head.role == 1 ? p.k_gamma : p.iq_gamma);
        __memcpy(gamma, weights, head.width * sizeof(float), GDRAM2NRAM);
        if (local_rows % 32 == 0) {
          // A feature-major view makes every row's norm a channel. It replaces
          // Rows scalar reads/syncs with one pool and one cycle operation.
          // projected retains the model's BF16 projection boundary.
          auto* transposed = reinterpret_cast<bfloat16_t*>(accum);
          __bang_transpose(transposed, projected, local_rows, head.width);
          __bang_bfloat162float(normed, transposed, local_rows * head.width);
          __bang_mul(accum, normed, normed, local_rows * head.width);
          __bang_sumpool(
              reduction, accum, local_rows, 1, head.width, 1, head.width, 1, 1);
          __bang_mul_scalar(
              reduction, reduction, 1.0f / head.width, local_rows);
          __bang_add_scalar(reduction, reduction, p.eps, local_rows);
          __bang_rsqrt(reduction, reduction, local_rows);
          __bang_cycle_mul(
              normed, normed, reduction, local_rows * head.width, local_rows);
          __bang_transpose(accum, normed, head.width, local_rows);
          __bang_cycle_mul(
              accum, accum, gamma, local_rows * head.width, head.width);
          __bang_float2bfloat16(projected, accum, local_rows * head.width);
          // accum and gamma have no remaining norm consumers. Reuse them for
          // the compact RoPE prefix and its per-feature signs, respectively.
          auto* rope_input = reinterpret_cast<bfloat16_t*>(accum);
          auto* signs = reinterpret_cast<bfloat16_t*>(gamma);
          const int32_t rotary_half = p.rotary_dim / 2;
          const int32_t rope_bytes = p.rotary_dim * sizeof(bfloat16_t);
          const int32_t row_bytes = head.width * sizeof(bfloat16_t);
          __sync();  // Compute projected -> Move reads of projected.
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
                         local_rows - 1);
          __memcpy_async(sine,
                         static_cast<const bfloat16_t*>(p.sine.data) +
                             row_start * p.sine.stride[0],
                         rope_bytes,
                         GDRAM2NRAM,
                         rope_bytes,
                         p.sine.stride[0] * sizeof(bfloat16_t),
                         local_rows - 1);
          __bang_write_value(
              signs, rotary_half, static_cast<bfloat16_t>(-1.0f));
          __bang_write_value(
              signs + rotary_half, rotary_half, static_cast<bfloat16_t>(1.0f));
          __sync();  // IO and Move inputs -> Compute RoPE.
          __bang_cycle_mul(
              rotated, rotated, signs, local_rows * p.rotary_dim, p.rotary_dim);
          apply_rope_final_bf16(rope_input,
                                rope_input,
                                rotated,
                                cosine,
                                sine,
                                rope_scratch,
                                local_rows * p.rotary_dim);
          __sync();  // Compute compact RoPE -> Move back to head layout.
          __memcpy_async(projected,
                         rope_input,
                         rope_bytes,
                         NRAM2NRAM,
                         row_bytes,
                         rope_bytes,
                         local_rows - 1);
        } else {
          for (int32_t row = 0; row < local_rows; ++row) {
            float* values = accum;
            bfloat16_t* result = projected + row * head.width;
            __bang_bfloat162float(values, result, head.width);
            __bang_mul(squares, values, values, head.width);
            __bang_sumpool(
                reduction, squares, 1, 1, head.width, 1, head.width, 1, 1);
            __bang_mul_scalar(reduction, reduction, 1.0f / head.width, 1);
            __bang_add_scalar(reduction, reduction, p.eps, 1);
            __bang_rsqrt(reduction, reduction, 1);
            __sync();
            __bang_mul_scalar(values, values, reduction[0], head.width);
            __bang_mul(values, values, gamma, head.width);
            __bang_float2bfloat16(result, values, head.width);
            __memcpy(cosine,
                     static_cast<const bfloat16_t*>(p.cosine.data) +
                         (row_start + row) * p.cosine.stride[0],
                     p.rotary_dim * sizeof(bfloat16_t),
                     GDRAM2NRAM);
            __memcpy(sine,
                     static_cast<const bfloat16_t*>(p.sine.data) +
                         (row_start + row) * p.sine.stride[0],
                     p.rotary_dim * sizeof(bfloat16_t),
                     GDRAM2NRAM);
            const int32_t rotary_half = p.rotary_dim / 2;
            __bang_mul_scalar(rotated,
                              result + rotary_half,
                              static_cast<bfloat16_t>(-1.0f),
                              rotary_half);
            __memcpy(rotated + rotary_half,
                     result,
                     rotary_half * sizeof(bfloat16_t),
                     NRAM2NRAM);
            __sync();  // Complete rotated half-copy before FP32 RoPE reads.
            apply_rope_final_bf16(result,
                                  result,
                                  rotated,
                                  cosine,
                                  sine,
                                  rope_scratch,
                                  p.rotary_dim);
          }
        }
      }
      if (head.role == 0 || head.role == 2 || head.role == 4) {
        // Complete the Compute producer before IO reads projected.
        __sync();
        auto* output = static_cast<bfloat16_t*>(
            head.role == 0 ? p.query
                           : (head.role == 2 ? p.index_query : p.gate));
        const int64_t stride =
            int64_t{head.role == 2 ? p.index_heads : p.q_heads} * head.width;
        __memcpy_async(
            output + row_start * stride + int64_t{head.head} * head.width,
            projected,
            head.width * sizeof(bfloat16_t),
            NRAM2GDRAM,
            stride * sizeof(bfloat16_t),
            head.width * sizeof(bfloat16_t),
            local_rows - 1);
      } else {
        const View cache =
            head.role == 1 ? p.key_cache
                           : (head.role == 5 ? p.value_cache : p.index_cache);
        // Close projected Compute and any norm/RoPE Move before reusing B.
        // A and B then remain immutable until the final cluster barrier.
        __sync();
        if (!p.dense_cache) {
          const int32_t slot_bytes =
              p.slots.int64 ? sizeof(int64_t) : sizeof(int32_t);
          const auto* slot_source = static_cast<const char*>(p.slots.data) +
                                    row_start * p.slots.stride[0] * slot_bytes;
          if (p.slots.stride[0] == 1) {
            __memcpy_async(
                cached_slots, slot_source, local_rows * slot_bytes, GDRAM2NRAM);
          } else {
            __memcpy_async(cached_slots,
                           slot_source,
                           slot_bytes,
                           GDRAM2NRAM,
                           slot_bytes,
                           p.slots.stride[0] * slot_bytes,
                           local_rows - 1);
          }
        }
        if (head.role == 3) {
          const int32_t rope_bytes = p.rotary_dim * sizeof(bfloat16_t);
          __memcpy_async(cosine,
                         static_cast<const bfloat16_t*>(p.cosine.data) +
                             row_start * p.cosine.stride[0],
                         rope_bytes,
                         GDRAM2NRAM,
                         rope_bytes,
                         p.cosine.stride[0] * sizeof(bfloat16_t),
                         local_rows - 1);
          __memcpy_async(sine,
                         static_cast<const bfloat16_t*>(p.sine.data) +
                             row_start * p.sine.stride[0],
                         rope_bytes,
                         GDRAM2NRAM,
                         rope_bytes,
                         p.sine.stride[0] * sizeof(bfloat16_t),
                         local_rows - 1);
        }
        __sync();  // Metadata and packed-index RoPE IO -> scalar/IO consumers.
        const int32_t record_width =
            head.width + (head.role == 3 ? 2 * p.rotary_dim : 0);
        const bool can_batch =
            cache.stride[2] >= record_width &&
            cache.stride[2] <=
                std::numeric_limits<uint32_t>::max() / sizeof(bfloat16_t);
        const uint32_t destination_stride =
            can_batch ? cache.stride[2] * sizeof(bfloat16_t) : 0;
        for (int32_t row = 0; row < local_rows;) {
          const int64_t slot = cached_slot_at(p, cached_slots, row_start, row);
          if (slot < 0 || slot >= p.cache_pages * p.page_size) {
            ++row;
            continue;
          }
          // A run cannot cross a physical page: the next page has a different
          // outer stride. Disjoint records preserve the original store order.
          int32_t run_rows = 1;
          if (can_batch) {
            const int32_t limit = static_cast<int32_t>(std::min<int64_t>(
                local_rows - row, p.page_size - slot % p.page_size));
            while (run_rows < limit) {
              const int64_t next =
                  cached_slot_at(p, cached_slots, row_start, row + run_rows);
              if (next != slot + run_rows) break;
              ++run_rows;
            }
          }
          auto* destination = static_cast<bfloat16_t*>(cache.data) +
                              (slot / p.page_size) * cache.stride[0] +
                              int64_t{head.head} * cache.stride[1] +
                              (slot % p.page_size) * cache.stride[2];
          store_cache_rows(destination,
                           projected + row * head.width,
                           head.width,
                           destination_stride,
                           run_rows);
          if (head.role == 3) {
            store_cache_rows(destination + p.index_dim,
                             cosine + row * p.rotary_dim,
                             p.rotary_dim,
                             destination_stride,
                             run_rows);
            store_cache_rows(destination + p.index_dim + p.rotary_dim,
                             sine + row * p.rotary_dim,
                             p.rotary_dim,
                             destination_stride,
                             run_rows);
          }
          row += run_rows;
        }
      }
    }
    __sync_cluster();
  }
}
