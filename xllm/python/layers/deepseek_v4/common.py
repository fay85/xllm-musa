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

"""Shared contracts and device checks for DeepSeek-V4 layers."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import torch

# Lower bound for the magnitude before the signed square root.
ENGRAM_GATE_CLAMP = 1e-6


@cache
def is_ascend_a3(device: torch.device) -> bool:
    """Check the device name used by the Ascend A3 Engram kernels."""
    if device.type != "npu":
        return False

    import torch

    return torch.npu.get_device_name(device).startswith("Ascend910_93")


class DeepseekV4LayerConfig(Protocol):
    """Configuration fields read by DeepSeek-V4 MXFP8 layers.

    The concrete configuration is owned by the higher-level ``models``
    package. Layers consume this structural contract so they do not need to
    depend on the model implementation.
    """

    hidden_size: int
    tp_size: int
