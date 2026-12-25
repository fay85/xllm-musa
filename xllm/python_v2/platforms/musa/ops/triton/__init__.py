# Copyright 2026 The xLLM Authors.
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

import os


def ensure_triton_cache_dir() -> None:
    """Keep JIT artifacts out of the read-only image layer by default."""
    if "TRITON_CACHE_DIR" in os.environ:
        return
    os.environ.setdefault(
        "TRITON_CACHE_DIR",
        os.path.join(os.environ.get("XLLM_TRITON_CACHE_ROOT", "/tmp"), "xllm-triton-cache"),
    )
