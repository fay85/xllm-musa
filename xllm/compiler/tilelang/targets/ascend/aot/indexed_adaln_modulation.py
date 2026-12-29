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
    indexed_adaln_modulation as kernel_impl,
)
from xllm.python.kernels_npu.tilelang import (
    utils as tilelang_utils,
)
from xllm.python.kernels_npu.tilelang.indexed_adaln_modulation import (
    DEFAULT_DTYPE,
    KERNEL_PASS_CONFIGS,
    OP_MODE_SCALE_SHIFT,
    SUPPORTED_HIDDEN_SIZES,
    SUPPORTED_OP_MODES,
    _run_ref_check,
    build_indexed_adaln_modulation_kernel,
    detect_vec_core_num,
)

from ....common.spec import DispatchField, TilelangKernel, register_kernel

DEPENDENCY_MODULES = (kernel_impl, tilelang_utils)


@register_kernel
class IndexedAdalnModulationKernel(TilelangKernel):
    KERNEL_NAME = "indexed_adaln_modulation"
    DISPATCH_SCHEMA = [
        DispatchField("hidden_size", "int32"),
        DispatchField("op_mode", "int32"),
        DispatchField("dtype", "dtype"),
    ]
    SPECIALIZATIONS = [
        {
            "variant_key": f"h{hidden_size}_m{op_mode}_{DEFAULT_DTYPE}",
            "hidden_size": hidden_size,
            "op_mode": op_mode,
            "dtype": DEFAULT_DTYPE,
        }
        for hidden_size in SUPPORTED_HIDDEN_SIZES
        for op_mode in SUPPORTED_OP_MODES
    ]

    @staticmethod
    def generate_source(hidden_size: int, op_mode: int, dtype: str) -> str:
        if dtype != DEFAULT_DTYPE:
            raise ValueError(
                f"indexed_adaln_modulation only supports dtype={DEFAULT_DTYPE}, got {dtype}"
            )
        tilelang.disable_cache()
        tilelang_kernel = build_indexed_adaln_modulation_kernel(
            hidden_size=hidden_size,
            op_mode=op_mode,
            vec_core_num=detect_vec_core_num(),
        )
        with tilelang.tvm.transform.PassContext(opt_level=3, config=KERNEL_PASS_CONFIGS):
            kernel = tilelang.engine.lower(tilelang_kernel)
        return kernel.kernel_source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate TileLang AscendC source for indexed_adaln_modulation AOT kernel."
    )
    parser.add_argument("--output", type=Path, required=True, help="Output AscendC .cpp file")
    parser.add_argument("--hidden-size", type=int, default=5376)
    parser.add_argument("--op-mode", type=int, default=OP_MODE_SCALE_SHIFT)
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
        IndexedAdalnModulationKernel.generate_source(
            hidden_size=args.hidden_size,
            op_mode=args.op_mode,
            dtype=args.dtype,
        ),
        encoding="utf-8",
    )
    if not args.skip_ref_check:
        _run_ref_check(
            hidden_size=args.hidden_size,
            op_mode=args.op_mode,
        )


if __name__ == "__main__":
    main()
