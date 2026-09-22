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

"""Compatibility imports for the former DP MoE helper module."""

from xllm.python.layers.moe_parallel import (
    _NO_SCATTER,
    DpScatterState,
    dp_gather_tokens,
    reduce_and_scatter,
)

__all__ = [
    "DpScatterState",
    "dp_gather_tokens",
    "reduce_and_scatter",
    "_NO_SCATTER",
]
