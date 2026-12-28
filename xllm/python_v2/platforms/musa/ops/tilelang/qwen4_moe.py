# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Small-batch BF16 expert projections for Qwen4 on MUSA."""

from functools import cache

import tilelang
import tilelang.language as T
import torch


@cache
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: False,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
    }
)
def _expert_gemm(experts: int, width: int, depth: int) -> object:
    assignments = T.dynamic("assignments")
    tile_rows, tile_cols, block_k = 16, 64, 64

    @T.prim_func
    def kernel(
        inputs: T.Tensor((assignments, depth), "bfloat16"),
        weight: T.Tensor((experts, width, depth), "bfloat16"),
        ends: T.Tensor((experts,), "int32"),
        output: T.Tensor((assignments, width), "bfloat16"),
    ) -> None:
        with T.Kernel(width // tile_cols, experts, threads=128) as (block, expert):
            start = T.if_then_else(expert > 0, ends[expert - 1], 0)
            end = ends[expert]
            column = block * tile_cols
            activations = T.alloc_shared((tile_rows, block_k), "bfloat16")
            weights = T.alloc_shared((tile_cols, block_k), "bfloat16")
            total = T.alloc_fragment((tile_rows, tile_cols), "float32")
            for chunk in T.serial(T.ceildiv(end - start, tile_rows)):
                base = start + chunk * tile_rows
                T.clear(total)
                for group in T.Pipelined(depth // block_k, num_stages=2):
                    T.copy(
                        weight[expert, column : column + tile_cols, group * block_k : (group + 1) * block_k], weights
                    )
                    for row, lane in T.Parallel(tile_rows, block_k):
                        activations[row, lane] = T.if_then_else(
                            base + row < end, inputs[base + row, group * block_k + lane], T.cast(0, "bfloat16")
                        )
                    T.gemm(activations, weights, total, transpose_B=True)
                for row, lane in T.Parallel(tile_rows, tile_cols):
                    if base + row < end:
                        output[base + row, column + lane] = T.cast(total[row, lane], "bfloat16")

    return kernel


def bf16_expert_gemm(inputs: torch.Tensor, weight: torch.Tensor, ends: torch.Tensor, output: torch.Tensor) -> None:
    _expert_gemm(*weight.shape)(inputs, weight, ends, output)
