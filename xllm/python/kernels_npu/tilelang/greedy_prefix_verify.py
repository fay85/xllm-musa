# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import tilelang.language as T
from tilelang import tvm

VEC_NUM = 2
TILE_IDS = 64
WINDOW_IDS = TILE_IDS
GREEDY_PREFIX_VERIFY_PASS_CONFIGS = {
    "tl.ascend_auto_sync": False,
    "tl.ascend_memory_planning": True,
    "tl.ascend_auto_cross_core_sync": False,
    "tl.ascend_auto_cv_combine": False,
}


def build_greedy_prefix_verify_kernel(
    task_count: int,
) -> tvm.tir.PrimFunc:
    """Build with INT32 indices; callers must validate metadata and storage spans."""
    if task_count <= 0 or task_count > (1 << 31) - 1 or task_count % VEC_NUM != 0:
        raise ValueError(f"task_count must fit positive int32 and be divisible by {VEC_NUM}, got {task_count}")

    @T.prim_func
    def greedy_prefix_verify(
        draft_handle: T.handle,
        target_handle: T.handle,
        masked_handle: T.handle,
        batch_size: T.int32,
        draft_width: T.int32,
        draft_stride0: T.int32,
        draft_stride1: T.int32,
        target_stride0: T.int32,
        target_stride1: T.int32,
    ) -> None:
        # Exact shape expressions use the explicit INT32 metadata, avoiding
        # inferred shape variables that the Ascend ABI declares as INT64.
        draft = T.match_buffer(
            draft_handle,
            (
                T.Select(
                    (batch_size > 0) & (draft_width > 0),
                    T.max(batch_size - 1, 0) * draft_stride0 + T.max(draft_width - 1, 0) * draft_stride1 + 1,
                    0,
                ),
            ),
            "int64",
        )
        target = T.match_buffer(
            target_handle,
            (
                T.Select(
                    (batch_size > 0) & (draft_width > 0),
                    T.max(batch_size - 1, 0) * target_stride0 + draft_width * target_stride1 + 1,
                    0,
                ),
            ),
            "int64",
        )
        masked = T.match_buffer(masked_handle, (batch_size * (draft_width + 1),), "int32")
        with T.Kernel(task_count // VEC_NUM, is_npu=True) as (cid, vid), T.Scope("V"):
            task_id = T.alloc_var("int32")
            task_id = cid * VEC_NUM + vid
            sequences_per_task = batch_size // task_count
            extra_sequences = batch_size % task_count
            sequence_start = task_id * sequences_per_task + T.min(task_id, extra_sequences)
            valid_sequences = sequences_per_task + T.if_then_else(task_id < extra_sequences, 1, 0)
            ids_per_tile = T.alloc_var("int32")
            target_capacity = (WINDOW_IDS - 1) // T.max(target_stride1, T.int32(1)) + 1
            ids_per_tile = T.min(T.int32(TILE_IDS), target_capacity)
            draft_capacity = (WINDOW_IDS - 1) // T.max(draft_stride1, T.int32(1)) + 1
            ids_per_tile = T.min(ids_per_tile, draft_capacity)
            target_native_ub = T.alloc_ub((WINDOW_IDS,), "int64")
            draft_native_ub = T.alloc_ub((WINDOW_IDS,), "int64")
            window_i32_ub = T.alloc_ub((WINDOW_IDS,), "int32")
            full_ub = T.alloc_ub((TILE_IDS,), "int32")
            masked_ub = T.alloc_ub((TILE_IDS,), "int32")
            draft_i32_ub = T.alloc_ub((TILE_IDS,), "int32")
            offsets_ub = T.alloc_ub((TILE_IDS,), "uint32")
            indices_ub = T.alloc_ub((TILE_IDS,), "int32")
            offsets_i32_ub = T.alloc_ub((TILE_IDS,), "int32")
            rejected_ub = T.alloc_ub((TILE_IDS,), "int32")
            full_u16_ub = T.alloc_ub((TILE_IDS * 2,), "uint16")
            rejected_u16_ub = T.alloc_ub((TILE_IDS * 2,), "uint16")
            masked_u16_ub = T.alloc_ub((TILE_IDS * 2,), "uint16")
            equal_bits_ub = T.alloc_ub((TILE_IDS // 8,), "uint8")
            bonus_native_ub = T.alloc_ub((8,), "int64")
            bonus_i32_ub = T.alloc_ub((8,), "int32")
            rejected = T.alloc_var("int32")
            first_reject = T.alloc_var("int32")
            equal_byte = T.alloc_var("int32")
            # Or operates on 16-bit lanes; preserve all INT32 bits.
            T.reinterpretcast(full_u16_ub, full_ub, "uint16_t")
            T.reinterpretcast(rejected_u16_ub, rejected_ub, "uint16_t")
            T.reinterpretcast(masked_u16_ub, masked_ub, "uint16_t")
            T.tile.createvecindex(indices_ub, 0)
            T.pipe_barrier("v")

            for local_sequence in T.serial(valid_sequences):
                sequence_idx = sequence_start + local_sequence
                rejected = 0
                for tile in T.serial(draft_width // ids_per_tile + 1):
                    # The output is pre-filled with -1; tiles after the sequence_idx's
                    # first rejection are no-ops.
                    if rejected != 0:
                        T.loop_break()
                    col_start = tile * ids_per_tile
                    valid_count = T.min(ids_per_tile, draft_width + 1 - col_start)
                    target_count = T.min(
                        T.int32(TILE_IDS), T.max(T.int32(0), T.min(valid_count, draft_width - col_start))
                    )
                    T.tile.fill(full_ub, 0)
                    T.tile.fill(rejected_ub, 0)
                    T.set_flag("v", "mte2", 0)
                    T.wait_flag("v", "mte2", 0)
                    if target_count > 0:
                        target_offset = sequence_idx * target_stride0 + col_start * target_stride1
                        target_span = (target_count - 1) * target_stride1 + 1
                        T.copy(
                            target[target_offset : target_offset + target_span],
                            target_native_ub,
                        )
                        if target_stride1 == 1:
                            T.set_flag("mte2", "v", 0)
                            T.wait_flag("mte2", "v", 0)
                            T.tile.cast(full_ub, target_native_ub, "CAST_NONE", target_count)
                        if target_stride1 != 1:
                            # Padded lanes reuse the last valid ID within the window.
                            T.tile.min(offsets_i32_ub, indices_ub, target_count - 1)
                            T.pipe_barrier("v")
                            T.tile.mul(offsets_i32_ub, offsets_i32_ub, target_stride1)
                            T.pipe_barrier("v")
                            T.tile.mul(offsets_i32_ub, offsets_i32_ub, 4)
                            T.pipe_barrier("v")
                            T.reinterpretcast(offsets_ub, offsets_i32_ub, "uint32_t")
                            T.set_flag("mte2", "v", 0)
                            T.wait_flag("mte2", "v", 0)
                            T.tile.cast(window_i32_ub, target_native_ub, "CAST_NONE", target_span)
                            T.pipe_barrier("v")
                            T.tile.gather(full_ub, window_i32_ub, offsets_ub, 0)

                        T.set_flag("v", "mte2", 0)
                        T.wait_flag("v", "mte2", 0)
                        T.set_flag("v", "s", 0)
                        T.wait_flag("v", "s", 0)
                        draft_offset = sequence_idx * draft_stride0 + col_start * draft_stride1
                        draft_span = (target_count - 1) * draft_stride1 + 1
                        T.copy(
                            draft[draft_offset : draft_offset + draft_span],
                            draft_native_ub,
                        )
                        if draft_stride1 == 1:
                            T.set_flag("mte2", "v", 0)
                            T.wait_flag("mte2", "v", 0)
                            # Compare reads all 64 lanes, including short-tile padding.
                            T.tile.fill(draft_i32_ub, 0)
                            T.tile.cast(draft_i32_ub, draft_native_ub, "CAST_NONE", target_count)
                        if draft_stride1 != 1:
                            T.tile.min(offsets_i32_ub, indices_ub, target_count - 1)
                            T.pipe_barrier("v")
                            T.tile.mul(offsets_i32_ub, offsets_i32_ub, draft_stride1)
                            T.pipe_barrier("v")
                            T.tile.mul(offsets_i32_ub, offsets_i32_ub, 4)
                            T.pipe_barrier("v")
                            T.reinterpretcast(offsets_ub, offsets_i32_ub, "uint32_t")
                            T.set_flag("mte2", "v", 0)
                            T.wait_flag("mte2", "v", 0)
                            T.tile.cast(window_i32_ub, draft_native_ub, "CAST_NONE", draft_span)
                            T.pipe_barrier("v")
                            T.tile.gather(draft_i32_ub, window_i32_ub, offsets_ub, 0)
                        T.pipe_barrier("v")
                        T.tile.compare(equal_bits_ub, draft_i32_ub, full_ub, "EQ")

                    if target_count < valid_count:
                        T.set_flag("v", "mte2", 0)
                        T.wait_flag("v", "mte2", 0)
                        T.copy(
                            target[sequence_idx * target_stride0 + draft_width * target_stride1], bonus_native_ub[0:1]
                        )
                        T.set_flag("mte2", "v", 0)
                        T.wait_flag("mte2", "v", 0)
                        T.tile.cast(bonus_i32_ub, bonus_native_ub, "CAST_NONE", 1)
                        T.set_flag("v", "s", 0)
                        T.wait_flag("v", "s", 0)
                        full_ub[target_count] = bonus_i32_ub[0]

                    T.set_flag("v", "s", 0)
                    T.wait_flag("v", "s", 0)
                    first_reject = valid_count
                    for index in T.serial(valid_count):
                        if index < target_count:
                            if index % 8 == 0:
                                equal_byte = T.Cast("int32", equal_bits_ub[index // 8])
                            equal_bit = (equal_byte >> (index % 8)) & 1
                            if equal_bit == 0:
                                first_reject = T.min(first_reject, index)
                                rejected = 1
                    T.set_flag("s", "v", 0)
                    T.wait_flag("s", "v", 0)
                    # Keep the first rejected target as replacement.
                    T.tile.add(rejected_ub, indices_ub, -first_reject)
                    T.tile.max(rejected_ub, rejected_ub, 0)
                    T.tile.min(rejected_ub, rejected_ub, 1)
                    T.tile.mul(rejected_ub, rejected_ub, -1)
                    T.tile.bitwise_or(masked_u16_ub, full_u16_ub, rejected_u16_ub)

                    T.set_flag("s", "mte3", 0)
                    T.wait_flag("s", "mte3", 0)
                    T.set_flag("v", "mte3", 0)
                    T.wait_flag("v", "mte3", 0)
                    output_offset = sequence_idx * (draft_width + 1) + col_start
                    T.copy(masked_ub, masked[output_offset : output_offset + valid_count])
                    T.set_flag("mte3", "v", 0)
                    T.wait_flag("mte3", "v", 0)
                    T.set_flag("mte3", "s", 0)
                    T.wait_flag("mte3", "s", 0)

    return greedy_prefix_verify
