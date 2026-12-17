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

"""Fuse packed vision QKV splitting and rotary embedding."""

import tilelang
import tilelang.language as T


# Match the separate FP32 multiply and add rounding of the eager path.
@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["-ffp-contract=off"]})
def vision_qkv_rotary_kernel(heads: int, dim: int, dtype: str, table_dtype: str) -> object:
    tokens = T.dynamic("tokens")
    width = heads * dim

    @T.prim_func
    def _kernel(
        qkv: T.Tensor((tokens, 3, heads, dim), dtype),
        cos: T.Tensor((tokens, dim), table_dtype),
        sin: T.Tensor((tokens, dim), table_dtype),
        output: T.Tensor((3, tokens, heads, dim), dtype),
    ) -> None:
        with T.Kernel(T.ceildiv(width, 256), tokens, threads=256) as (block, token):
            for lane in T.Parallel(256):
                column = block * 256 + lane
                if column < width:
                    head = column // dim
                    pos = column % dim
                    other = (pos + dim // 2) % dim
                    for plane in T.unroll(2):
                        value = T.cast(qkv[token, plane, head, pos], "float32")
                        rotated = T.cast(qkv[token, plane, head, other], "float32")
                        signed_rotated = T.if_then_else(pos < dim // 2, -rotated, rotated)
                        output[plane, token, head, pos] = T.cast(
                            value * T.cast(cos[token, pos], "float32")
                            + signed_rotated * T.cast(sin[token, pos], "float32"),
                            dtype,
                        )
                    output[2, token, head, pos] = qkv[token, 2, head, pos]

    return _kernel
