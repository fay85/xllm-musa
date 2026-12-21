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

"""Unified scheduling, startup latency profiling, and Ulysses SP/DP engine for vision encoders."""

from __future__ import annotations

from xllm.python import distributed

from .scheduling import _fit_nnls, lpt_item_assignment, select_dynamic_parallel_mode
from .ulysses import VisionBatchContext, shard_sequence_tensor
from .varlen_attention import vision_varlen_attention
from .vision_config import (
    EncoderLatencyModel,
    EncoderParallelConfig,
    EncoderParallelMode,
    SequenceParallelLayout,
    VisionParallelSpec,
    build_cu_seqlens_end,
    build_spatial_merge_pos_ids,
    resolve_encoder_parallel_mode,
)
from .vision_runner import VisionParallelRunner, all_gather_variable_rows, data_parallel_encode

__all__ = [
    "EncoderLatencyModel",
    "EncoderParallelConfig",
    "EncoderParallelMode",
    "SequenceParallelLayout",
    "VisionBatchContext",
    "VisionParallelRunner",
    "VisionParallelSpec",
    "_fit_nnls",
    "all_gather_variable_rows",
    "build_cu_seqlens_end",
    "build_spatial_merge_pos_ids",
    "data_parallel_encode",
    "distributed",
    "lpt_item_assignment",
    "resolve_encoder_parallel_mode",
    "select_dynamic_parallel_mode",
    "shard_sequence_tensor",
    "vision_varlen_attention",
]
