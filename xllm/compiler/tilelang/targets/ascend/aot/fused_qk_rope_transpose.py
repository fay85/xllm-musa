# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

import argparse
from pathlib import Path

import tilelang

from xllm.python.kernels_npu.tilelang import (
    fused_qk_rope_transpose as kernel_impl,
)
from xllm.python.kernels_npu.tilelang import (
    utils as tilelang_utils,
)
from xllm.python.kernels_npu.tilelang.fused_qk_rope_transpose import (
    DEFAULT_DTYPE,
    KERNEL_PASS_CONFIGS,
    SUPPORTED_HEAD_DIM,
    SUPPORTED_NUM_HEADS,
    SUPPORTED_ROPE_DIM,
    _run_ref_check,
    build_fused_qk_rope_transpose_kernel,
    detect_vec_core_num,
)

from ....common.spec import DispatchField, TilelangKernel, register_kernel

DEPENDENCY_MODULES = (kernel_impl, tilelang_utils)


@register_kernel
class FusedQkRopeTransposeKernel(TilelangKernel):
    KERNEL_NAME = "fused_qk_rope_transpose"
    DISPATCH_SCHEMA = [
        DispatchField("head_dim", "int32"),
        DispatchField("rope_dim", "int32"),
        DispatchField("num_heads", "int32"),
        DispatchField("dtype", "dtype"),
    ]
    SPECIALIZATIONS = [
        {
            "variant_key": (
                f"hd{SUPPORTED_HEAD_DIM}_rd{SUPPORTED_ROPE_DIM}_nh{num_heads}_{DEFAULT_DTYPE}"
            ),
            "head_dim": SUPPORTED_HEAD_DIM,
            "rope_dim": SUPPORTED_ROPE_DIM,
            "num_heads": num_heads,
            "dtype": DEFAULT_DTYPE,
        }
        for num_heads in SUPPORTED_NUM_HEADS
    ]

    @staticmethod
    def generate_source(
        head_dim: int,
        rope_dim: int,
        num_heads: int,
        dtype: str,
    ) -> str:
        if dtype != DEFAULT_DTYPE:
            raise ValueError(
                f"fused_qk_rope_transpose only supports dtype={DEFAULT_DTYPE}, got {dtype}"
            )
        tilelang.disable_cache()
        tilelang_kernel = build_fused_qk_rope_transpose_kernel(
            head_dim=head_dim,
            rope_dim=rope_dim,
            num_heads=num_heads,
            vec_core_num=detect_vec_core_num(),
        )
        with tilelang.tvm.transform.PassContext(opt_level=3, config=KERNEL_PASS_CONFIGS):
            kernel = tilelang.engine.lower(tilelang_kernel)
        return kernel.kernel_source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate TileLang AscendC source for fused_qk_rope_transpose AOT kernel."
    )
    parser.add_argument("--output", type=Path, required=True, help="Output AscendC .cpp file")
    parser.add_argument("--head-dim", type=int, default=SUPPORTED_HEAD_DIM)
    parser.add_argument("--rope-dim", type=int, default=SUPPORTED_ROPE_DIM)
    parser.add_argument("--num-heads", type=int, default=28)
    parser.add_argument("--dtype", type=str, default=DEFAULT_DTYPE)
    parser.add_argument(
        "--skip-ref-check",
        action="store_true",
        help="Skip runtime torch-reference check.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        FusedQkRopeTransposeKernel.generate_source(
            head_dim=args.head_dim,
            rope_dim=args.rope_dim,
            num_heads=args.num_heads,
            dtype=args.dtype,
        ),
        encoding="utf-8",
    )
    if not args.skip_ref_check:
        _run_ref_check(
            num_heads=args.num_heads,
            head_dim=args.head_dim,
            rope_dim=args.rope_dim,
        )


if __name__ == "__main__":
    main()
