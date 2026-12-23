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
#
# SPDX-License-Identifier: Apache-2.0

"""Resolve the Qwen4 operator package once per worker."""

from functools import cache
from importlib.util import find_spec
from types import ModuleType

import torch


@cache
def qwen4_transformer_ops() -> ModuleType | None:
    # The CANN 9.1 backport also provides a matching indexer and metadata.
    # Never pair its compressed page layout with the 9.1 built-in indexer.
    if find_spec("cann_ops_transformer_qwen4") is not None:
        import cann_ops_transformer_qwen4  # noqa: F401

        return torch.ops.xllm_qwen4
    if find_spec("cann_ops_transformer") is None:
        return None
    import cann_ops_transformer  # noqa: F401

    return torch.ops.cann_ops_transformer
