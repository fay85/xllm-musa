# Copyright 2026 The xLLM Authors. All Rights Reserved.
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
# ==============================================================================

from pathlib import Path

from setuptools import setup
import torch
import torch_musa
from torch_musa.utils import BuildExtension, MUSAExtension


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
TORCH_MUSA_ROOT = Path(torch_musa.__file__).resolve().parent
TORCH_ROOT = Path(torch.__file__).resolve().parent


setup(
    name="dsv4_fp8_moe_gemv_bench_ext",
    ext_modules=[
        MUSAExtension(
            name="dsv4_fp8_moe_gemv_bench_ext",
            sources=[str(HERE / "binding.cpp"), str(HERE / "kernel.mu")],
            include_dirs=[
                str(REPO_ROOT),
                str(REPO_ROOT / "xllm" / "core"),
                str(
                    TORCH_MUSA_ROOT
                    / "share"
                    / "generated_cuda_compatible"
                    / "include"
                ),
                str(
                    TORCH_MUSA_ROOT
                    / "share"
                    / "generated_cuda_compatible"
                    / "include"
                    / "torch"
                    / "csrc"
                    / "api"
                    / "include"
                ),
                str(TORCH_MUSA_ROOT / "share" / "torch_musa_codegen"),
                str(TORCH_ROOT / "include"),
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "mcc": [
                    "-O3",
                    "-std=c++20",
                    "-fplugin=/usr/local/musa/tools/musamapping/libMusaMapping.so",
                    "-DCCCL_DISABLE_NVFP8_SUPPORT",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
