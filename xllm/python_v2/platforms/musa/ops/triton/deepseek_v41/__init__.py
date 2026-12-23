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

"""DSV4.1 Triton kernels compiled at runtime instead of shipped as MUBIN.

Every kernel keeps the shape and rounding contract of the offline AOT export
it replaces, so a JIT build and a `v41_assets` MUBIN are the same computation.
Compilation happens on first use; `warmup()` compiles without launching, which
is what the graph warmup path calls before it captures.
"""

from xllm.python_v2.platforms.musa.ops.triton.deepseek_v41.indexer_score import (
    indexer_score,
    indexer_score_warmup,
)

__all__ = [
    "indexer_score",
    "indexer_score_warmup",
]
