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

"""Fused candidate packing and rank selection for greedy MUSA MTP."""

import tilelang
import tilelang.language as T

from xllm.python_v2.platforms.musa.ops.tilelang.fused_gated_norm import _PASS_CONFIG


@tilelang.jit(pass_configs=_PASS_CONFIG)
def pack_candidates_kernel(dtype: str, local_vocab_size: int) -> object:
    rows = T.dynamic("rows")

    @T.prim_func
    def _kernel(
        values: T.Tensor((rows,), dtype),
        indices: T.Tensor((rows,), "int64"),
        packed: T.Tensor((rows, 2), "int32"),
    ) -> None:
        with T.Kernel(T.ceildiv(rows, 128), threads=128) as (block,):
            for offset in T.Parallel(128):
                row = block * 128 + offset
                if row < rows:
                    score = T.cast(values[row], "float32")
                    # MUSA's small reductions may leave a sentinel index when
                    # all scores are -inf; greedy ties choose token zero.
                    invalid = indices[row] < 0 or indices[row] >= local_vocab_size or score == -T.infinity("float32")
                    packed[row, 0] = T.reinterpret(T.if_then_else(invalid, -T.infinity("float32"), score), "int32")
                    packed[row, 1] = T.if_then_else(invalid, 0, T.cast(indices[row], "int32"))

    return _kernel


@tilelang.jit(pass_configs=_PASS_CONFIG)
def select_candidate_kernel(tp_size: int, local_vocab_size: int) -> object:
    rows = T.dynamic("rows")

    @T.prim_func
    def _kernel(
        candidates: T.Tensor((tp_size, rows, 2), "int32"),
        tokens: T.Tensor((rows,), "int64"),
    ) -> None:
        with T.Kernel(T.ceildiv(rows, 128), threads=128) as (block,):
            for offset in T.Parallel(128):
                row = block * 128 + offset
                if row < rows:
                    score = T.alloc_local((1,), "float32")
                    token = T.alloc_local((1,), "int64")
                    score[0] = T.reinterpret(candidates[0, row, 0], "float32")
                    token[0] = T.cast(candidates[0, row, 1], "int64")
                    for rank in T.unroll(1, tp_size):
                        candidate = T.reinterpret(candidates[rank, row, 0], "float32")
                        if candidate > score[0] or (T.isnan(candidate) and not T.isnan(score[0])):
                            score[0] = candidate
                            token[0] = T.cast(candidates[rank, row, 1], "int64") + rank * local_vocab_size
                    tokens[row] = token[0]

    return _kernel
