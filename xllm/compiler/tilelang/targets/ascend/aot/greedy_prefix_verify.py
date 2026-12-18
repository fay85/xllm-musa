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

import tilelang
from compiler.tilelang.common.spec import DispatchField, TilelangKernel, register_kernel

from xllm.python.kernels_npu.tilelang import greedy_prefix_verify as kernel_impl
from xllm.python.kernels_npu.tilelang import utils as tilelang_utils
from xllm.python.kernels_npu.tilelang.greedy_prefix_verify import (
    GREEDY_PREFIX_VERIFY_PASS_CONFIGS,
    VEC_NUM,
    build_greedy_prefix_verify_kernel,
)

DEFAULT_TASK_COUNT = tilelang_utils.detect_vec_core_num()

DEPENDENCY_MODULES = (kernel_impl, tilelang_utils)


@register_kernel
class GreedyPrefixVerifyKernel(TilelangKernel):
    DISPATCH_SCHEMA = [DispatchField("task_count", "int32")]
    SPECIALIZATIONS = [
        {"variant_key": f"tasks_{task_count}", "task_count": task_count}
        for task_count in range(VEC_NUM, DEFAULT_TASK_COUNT + 1, VEC_NUM)
    ]

    @staticmethod
    def generate_source(task_count: int) -> str:
        tilelang.disable_cache()
        kernel = build_greedy_prefix_verify_kernel(task_count)
        with tilelang.tvm.transform.PassContext(opt_level=3, config=GREEDY_PREFIX_VERIFY_PASS_CONFIGS):
            lowered = tilelang.engine.lower(kernel)
        return str(lowered.kernel_source)
