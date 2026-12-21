# Copyright 2025-2026 The xLLM Authors.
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

"""Shared base for Python model-executor causal LMs.

A concrete model builds its own graph, lm_head, and config; the wiring that is
identical across models -- the weight-loading entry point and logits
computation -- lives here.

Model forward is driven by the runners owned by Python ModelExecutor;
PyCausalLM no longer calls model.forward() directly.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from xllm.python.model_loader import StateDictLike
    from xllm.python.models.vision_parallel import VisionParallelRunner


def pick_config_value(config: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        value = config.get(key)
        if value is not None:
            return value
    return default


def vision_spatial_position_ids(
    patch_height: int, patch_width: int, merge_size: int, device: torch.device
) -> torch.Tensor:
    """Return row and column IDs in spatial merge order."""
    vertical = torch.arange(patch_height, device=device).unsqueeze(1).expand(-1, w := patch_width)
    horizontal = torch.arange(w, device=device).unsqueeze(0).expand(patch_height, -1)
    ids = torch.stack((vertical, horizontal), dim=-1)
    merged_shape = (patch_height // merge_size, merge_size, w // merge_size, merge_size, 2)
    return ids.reshape(merged_shape).transpose(1, 2).reshape(-1, 2)


class PyModelBase(nn.Module):
    """Base class for causal LMs the C++ ``PyCausalLM`` bridge drives.

    Subclass contract:
      * build ``self.model`` as the runner's execution module;
      * provide logits and shared-weight access, using ``self.lm_head`` by default;
      * implement ``load_weights()``.
    """

    model: nn.Module
    lm_head: nn.Module | None
    vision_runner: VisionParallelRunner | None = None

    @classmethod
    def supports_rolling_weight(cls, config: dict) -> bool:
        """Whether this adapter implements the rolling-weight model contract."""
        del config
        return False

    @staticmethod
    def resolve_dtype(config: Mapping[str, object]) -> torch.dtype:
        """Resolve checkpoint dtype aliases with the runtime default."""
        dtype = config.get("dtype") or config.get("torch_dtype") or torch.bfloat16
        if isinstance(dtype, torch.dtype):
            return dtype
        resolved = getattr(torch, str(dtype), None)
        if not isinstance(resolved, torch.dtype):
            raise ValueError(f"Unknown dtype: {dtype!r}")
        return resolved

    def compute_logits(self, hidden: torch.Tensor, selected_idxes: torch.Tensor | None) -> torch.Tensor:
        if self.lm_head is None:
            raise RuntimeError("LM head must be loaded or shared before computing logits")
        if selected_idxes is not None and selected_idxes.numel() > 0:
            hidden = hidden.index_select(0, selected_idxes)
        return self.lm_head(hidden)

    def get_lm_head(self) -> nn.Module | None:
        return self.lm_head

    def get_token_embedding(self) -> nn.Module | None:
        return self.model.embed_tokens

    def share_lm_head(self, target_model: PyModelBase) -> None:
        if self.lm_head is None:
            self.lm_head = target_model.get_lm_head()

    def share_embed_tokens(self, target_model: PyModelBase) -> None:
        if self.get_token_embedding() is None and (embed_tokens := target_model.get_token_embedding()) is not None:
            self.model.embed_tokens = embed_tokens

    # -- weight loading -------------------------------------------------------
    def load_weights(
        self,
        state_dicts: Sequence[StateDictLike],
    ) -> None:
        """Load checkpoint weights into this model's parameters.

        Called by the C++ bridge (``PyCausalLM::load_model``).
        The model owns ALL weight transform logic: TP slicing, fused-weight
        concatenation, format conversion, etc.
        """
        raise NotImplementedError

    def supports_device_only_decode_inputs(self, kv_page_size: int) -> bool:
        """Declare whether the complete decode path needs no unready Host inputs.

        Model authors own this contract for input preparation and the selected
        operator and runner implementations. Ready Host shapes and configuration
        are allowed. kv_page_size is the physical tokens-per-page selected by
        the runtime, available before KV cache binding.
        """
        return False

    def adapt_weights_for_reference_model(
        self,
        reference_model_path: str,
    ) -> None:
        """Adapt loaded draft weights to the reference model's runtime basis."""
        del reference_model_path

    def profile_vision_encoder(
        self,
        *,
        probe_grids: Sequence[Sequence[Sequence[int]]] | None = None,
        clock_fn: Callable[[], float] | None = None,
        force: bool = False,
    ) -> None:
        """Calibrate dynamic vision encoder cost model when a VisionParallelRunner is attached."""
        if self.vision_runner is not None:
            self.vision_runner.profile(
                probe_grids=probe_grids,
                clock_fn=clock_fn,
                force=force,
            )
