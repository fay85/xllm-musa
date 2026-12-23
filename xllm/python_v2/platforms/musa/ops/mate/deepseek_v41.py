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

"""W4A8 masked MoE GEMM JIT compilation and bridge via the MATE vendor package."""

from __future__ import annotations

from functools import cache

import torch

_W4A8_ACTIVATION_RECIPE = (1, -1)


@cache
def warmup_w4a8_masked_gemm() -> str:
    """Build the per-token S4FP8 kernel from the pinned MATE template."""
    from mate.jit.gemm.masked_moe_gemm_mixed_dtype import gen_masked_moe_gemm_mixed_dtype_spec

    spec = gen_masked_moe_gemm_mixed_dtype_spec(torch.bfloat16, _W4A8_ACTIVATION_RECIPE)
    return str(spec.build())


def w4a8_masked_gemm(
    input: torch.Tensor,
    input_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    # The embedded Torch runtime needs xLLM's FP8 FFI tensor conversion and
    # stream guard. The kernel itself comes from the MATE compilation cache.
    return torch.ops.xllm_ops.deepseek_v41_w4a8_masked_gemm(
        input, input_scale, weight, weight_scale, counts, warmup_w4a8_masked_gemm(), True
    )


__all__ = [
    "w4a8_masked_gemm",
    "warmup_w4a8_masked_gemm",
]
