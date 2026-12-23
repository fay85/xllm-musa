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

"""Shared plumbing for the DSV4.1 Triton kernels."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from scripts.logger import logger


def ensure_triton_cache_dir() -> None:
    """Keep JIT artifacts out of the read-only image layer by default."""
    os.environ.setdefault(
        "TRITON_CACHE_DIR",
        os.path.join(os.environ.get("XLLM_TRITON_CACHE_ROOT", "/tmp"), "xllm-triton-cache"),
    )


def compile_without_launch(
    kernel: Any,
    grid: tuple[int, int, int],
    arguments: tuple[Any, ...],
    **constants: int,
) -> None:
    """Compile one launch configuration and leave it in the on-disk cache.

    Triton exposes ``JITFunction.warmup`` for exactly this; older builds only
    compile on a real launch, so fall back to the graph warmup forward pass
    instead of silently pretending the kernel is ready.
    """
    ensure_triton_cache_dir()
    warmup: Callable[..., Any] | None = getattr(kernel, "warmup", None)
    if warmup is None:
        logger.warning(
            "triton build without JITFunction.warmup; %s compiles on first launch",
            getattr(kernel, "__name__", kernel),
        )
        return
    compiled = warmup(*arguments, grid=grid, **constants)
    # Accessing the launcher initializes Triton MUSA's host stub and device
    # handle. Resolving those lazily would compile the stub during capture.
    _ = compiled.run


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)
