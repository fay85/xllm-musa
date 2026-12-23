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

from xllm.python.kernels_npu.tilelang import mtp_prepare_next_draft as kernel_impl

DEPENDENCY_MODULES = (kernel_impl,)


@register_kernel
class MtpPrepareNextDraftKernel(TilelangKernel):
    DISPATCH_SCHEMA = [DispatchField("token_bytes", "int32")]
    SPECIALIZATIONS = [{"variant_key": f"token_{size}", "token_bytes": size} for size in (4, 8)]

    @staticmethod
    def generate_source(token_bytes: int) -> str:
        tilelang.disable_cache()
        kernel = kernel_impl.build_mtp_prepare_next_draft_kernel(token_bytes)
        with tilelang.tvm.transform.PassContext(opt_level=3, config=kernel_impl.MTP_PREPARE_NEXT_DRAFT_PASS_CONFIGS):
            lowered = tilelang.engine.lower(kernel)
        return str(lowered.kernel_source).replace("KERNEL_TYPE_MIX_AIC_1_1", "KERNEL_TYPE_AIV_ONLY")
