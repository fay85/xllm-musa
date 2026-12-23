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

"""Prepare MTP draft extend without an ACLNN workspace or tiling call."""

import tilelang.language as T
from tilelang import tvm

MTP_PREPARE_NEXT_DRAFT_PASS_CONFIGS = {
    "tl.disable_safe_memory_legalize": True,
    "tl.ascend_auto_sync": False,
    "tl.ascend_memory_planning": True,
    "tl.ascend_auto_cross_core_sync": False,
    "tl.ascend_auto_cv_combine": False,
}


def build_mtp_prepare_next_draft_kernel(token_bytes: int) -> tvm.tir.PrimFunc:
    """Right-align the accepted prefix and gather its predicting hidden states."""
    token_dtype = "int64" if token_bytes == 8 else "int32"

    @T.prim_func
    def mtp_prepare_next_draft(
        tokens_handle: T.handle,
        hidden_handle: T.handle,
        placeholder_handle: T.handle,
        base_positions_handle: T.handle,
        base_lengths_handle: T.handle,
        table_handle: T.handle,
        output_tokens_handle: T.handle,
        output_hidden_handle: T.handle,
        output_positions_handle: T.handle,
        output_lengths_handle: T.handle,
        output_slots_handle: T.handle,
        batch_size: T.int32,
        speculative_width: T.int32,
        hidden_size: T.int32,
        table_columns: T.int32,
        block_size: T.int32,
    ) -> None:
        tokens = T.match_buffer(tokens_handle, (batch_size * speculative_width,), token_dtype)
        hidden = T.match_buffer(hidden_handle, (batch_size * speculative_width * hidden_size,), "uint16")
        placeholder = T.match_buffer(placeholder_handle, (T.max(hidden_size, 1),), "uint16")
        base_positions = T.match_buffer(base_positions_handle, (T.max(batch_size, 1),), "int32")
        base_lengths = T.match_buffer(base_lengths_handle, (T.max(batch_size, 1),), "int32")
        table = T.match_buffer(
            table_handle,
            (batch_size * table_columns,),
            "int32",
        )
        output_tokens = T.match_buffer(output_tokens_handle, (batch_size * speculative_width,), "int32")
        output_hidden = T.match_buffer(output_hidden_handle, (batch_size * speculative_width * hidden_size,), "uint16")
        output_positions = T.match_buffer(output_positions_handle, (batch_size * speculative_width,), "int32")
        output_lengths = T.match_buffer(output_lengths_handle, (batch_size * speculative_width,), "int32")
        output_slots = T.match_buffer(output_slots_handle, (batch_size * speculative_width,), "int32")
        num_tokens = batch_size * speculative_width
        metadata_cores = T.min(T.ceildiv(num_tokens, 16), 16)
        num_cores = metadata_cores + T.min(batch_size, 32)
        with T.Kernel(num_cores, threads=1, is_npu=True) as core:
            accepted = T.alloc_var("int32")
            cache_position = T.alloc_var("int32")
            request_idx = T.alloc_var("int32")
            hidden_tile = T.alloc_ub((32768,), "uint16")
            token = T.alloc_var("int32")
            slot = T.alloc_var("int32")
            if core < metadata_cores:
                # Keep each 64-byte metadata cache line on one writer.
                for group in T.serial(T.ceildiv(num_tokens, 16 * metadata_cores)):
                    first = (group * metadata_cores + core) * 16
                    for output_token_idx in T.serial(first, T.min(first + 16, num_tokens)):
                        sequence_id = output_token_idx // speculative_width
                        step = output_token_idx % speculative_width
                        if output_token_idx == first or step == 0:
                            accepted = 0
                            for index in T.serial(speculative_width):
                                if tokens[sequence_id * speculative_width + index] >= 0:
                                    accepted += 1
                        token_index = step - (speculative_width - accepted)
                        token = 0
                        slot = 0
                        if token_index >= 0:
                            token = T.Cast("int32", tokens[sequence_id * speculative_width + token_index])
                            cache_position = base_lengths[sequence_id] + token_index - 1
                            column = cache_position // block_size
                            if cache_position >= 0 and column < table_columns:
                                table_index = sequence_id * table_columns + column
                                block_id = table[table_index]
                                if block_id >= 0:
                                    slot = block_id * block_size + cache_position % block_size
                        output_tokens[output_token_idx] = token
                        output_positions[output_token_idx] = T.if_then_else(
                            token_index >= 0, base_positions[sequence_id] + token_index, 0
                        )
                        output_slots[output_token_idx] = slot
                        output_lengths[output_token_idx] = T.if_then_else(
                            token_index >= 0, base_lengths[sequence_id] + token_index, 1
                        )
            else:
                for group in T.serial(T.ceildiv(batch_size, 32)):
                    request_idx = group * 32 + core - metadata_cores
                    if request_idx < batch_size:
                        first = request_idx * speculative_width
                        accepted = 0
                        for step in T.serial(speculative_width):
                            if tokens[first + step] >= 0:
                                accepted += 1
                        padding = speculative_width - accepted
                        for part in T.unroll(2):
                            size = T.if_then_else(part == 0, T.min(padding, 1), accepted) * hidden_size
                            for chunk in T.serial(T.ceildiv(size, 32768)):
                                offset = chunk * 32768
                                tile_elements = T.min(32768, size - offset)
                                if part == 0:
                                    T.copy(placeholder[offset : offset + tile_elements], hidden_tile)
                                else:
                                    source = first * hidden_size + offset
                                    T.copy(hidden[source : source + tile_elements], hidden_tile)
                                T.set_flag("mte2", "mte3", 0)
                                T.wait_flag("mte2", "mte3", 0)
                                if part == 0:
                                    for pad in T.serial(padding):
                                        destination = (first + pad) * hidden_size + offset
                                        T.copy(hidden_tile, output_hidden[destination : destination + tile_elements])
                                else:
                                    destination = (first + padding) * hidden_size + offset
                                    T.copy(hidden_tile, output_hidden[destination : destination + tile_elements])
                                T.set_flag("mte3", "mte2", 0)
                                T.wait_flag("mte3", "mte2", 0)

    return mtp_prepare_next_draft
