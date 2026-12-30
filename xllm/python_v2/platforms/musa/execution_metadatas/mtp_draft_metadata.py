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

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.ops.cache import normalize_layer_caches


class _DraftSampling(Protocol):
    is_unconstrained_greedy: bool
    return_confidence: bool


def mtp_draft_selection(input_batch: InputBatch) -> tuple[torch.Tensor, int] | None:
    """Last accepted rows and the configured draft width, when present."""
    sampling = input_batch.sampling
    if sampling is None:
        return None
    if isinstance(sampling, MtpDraftMetadata):
        if sampling.selected_rows is None:
            return None
        return sampling.selected_rows, sampling.num_steps
    parameters = getattr(sampling, "parameters", None)
    steps = getattr(sampling, "num_draft_steps", None)
    if parameters is None or not isinstance(steps, int):
        return None
    selected = getattr(parameters, "selected_token_idxes", None)
    if not isinstance(selected, torch.Tensor):
        return None
    return selected, steps


def mtp_step_kv_lengths(
    kv_seq_lens: torch.Tensor, selected_rows: torch.Tensor, step: int | torch.Tensor
) -> torch.Tensor:
    """KV lengths for one step or a column of draft offsets. Invalid rows stay at length 1."""
    valid = selected_rows >= 0
    base = kv_seq_lens.index_select(0, selected_rows.clamp_min(0))
    return torch.where(valid, base + step, 1)


@dataclass
class MtpDraftMetadata:
    selected_rows: torch.Tensor | None
    num_steps: int
    max_seq_len: int = 0


class MtpDraftMetadataBuilder:
    metadata_type: type[object] = MtpDraftMetadata

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> MtpDraftMetadataBuilder:
        return cls(
            int(config.get("num_draft_steps", 1)),
            int(config.get("max_model_len", config.get("max_position_embeddings", 262144))),
        )

    def __init__(self, num_steps: int, max_model_len: int) -> None:
        if num_steps <= 0 or max_model_len <= 0:
            raise ValueError("MTP step count and model length must be positive")
        self.num_steps = num_steps
        self._max_model_len = max_model_len
        self._page_size = 0

    def bind_kv_caches(self, caches: Sequence[object]) -> None:
        key = next(cache.key for cache in normalize_layer_caches(caches) if cache.key is not None)
        self._page_size = key.shape[1]

    def _validate_inputs(
        self, input_batch: InputBatch, metadata: object | None
    ) -> tuple[torch.Tensor | None, int, int]:
        sampling = cast("_DraftSampling | MtpDraftMetadata | None", input_batch.sampling)
        if sampling is None:
            return None, 1, 0
        if not isinstance(sampling, MtpDraftMetadata) and (
            not sampling.is_unconstrained_greedy or sampling.return_confidence
        ):
            message = "Recursive MTP requires unconstrained greedy draft sampling"
            raise ValueError(message)
        selected, steps = mtp_draft_selection(input_batch) or (None, None)
        if (
            selected is None
            or selected.ndim != 1
            or selected.dtype not in (torch.int32, torch.int64)
            or not 0 < selected.numel() <= input_batch.num_tokens
        ):
            message = "Recursive MTP requires one selected row per request"
            raise ValueError(message)
        if steps != self.num_steps:
            raise ValueError("Recursive MTP step count must match the configured proposal width")
        if not isinstance(metadata, AttentionMetadataView) or metadata.block_table is None:
            raise ValueError("Recursive MTP requires a paged decode block table")
        lengths = metadata.kv_seq_lens_host_values
        if lengths is None or len(lengths) != input_batch.num_tokens or self._page_size <= 0:
            raise ValueError("Recursive MTP requires bound caches and per-row host KV lengths")
        maximum = max(lengths) + steps - 1
        if maximum > min(self._max_model_len, metadata.block_table.shape[1] * self._page_size):
            raise ValueError("Recursive MTP block table must cover every draft step")
        return selected, steps, maximum

    def _validate_for_persistent(
        self, persistent_metadata: object, input_batch: InputBatch, metadata: object | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not isinstance(persistent_metadata, MtpDraftMetadata):
            raise TypeError("Recursive MTP received invalid graph metadata")
        src_sel, steps, _ = self._validate_inputs(input_batch, metadata)
        if src_sel is None:
            if persistent_metadata.selected_rows is not None or persistent_metadata.num_steps != 1:
                raise ValueError("MTP graph sampling mode must match capture")
            return None, None
        selected = persistent_metadata.selected_rows
        if selected is None or persistent_metadata.num_steps != steps:
            raise ValueError("MTP graph sampling mode must match capture")
        if src_sel.numel() > selected.numel():
            raise ValueError("MTP selected-row count exceeds graph capacity")
        return src_sel, selected

    def build(self, input_batch: InputBatch, metadata: object | None) -> MtpDraftMetadata:
        selected, steps, maximum = self._validate_inputs(input_batch, metadata)
        if selected is None:
            return MtpDraftMetadata(None, 1)
        return MtpDraftMetadata(selected.to(device=input_batch.input_ids.device, dtype=torch.long), steps, maximum)

    def allocate_persistent(self, input_batch: InputBatch, metadata: object | None) -> MtpDraftMetadata:
        source = self.build(input_batch, metadata)
        if source.selected_rows is None:
            return source
        rows = input_batch.num_tokens_after_padding
        prefix_width = source.num_steps + 1
        if rows % prefix_width or source.selected_rows.numel() * prefix_width != input_batch.num_tokens:
            message = "Recursive MTP capture requires full verifier spans"
            raise ValueError(message)
        return MtpDraftMetadata(
            source.selected_rows.new_full((rows // prefix_width,), -1), source.num_steps, self._max_model_len
        )

    def prepare_fused_update(
        self,
        persistent_metadata: object,
        input_batch: InputBatch,
        metadata: object | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        src_sel, dst_sel = self._validate_for_persistent(persistent_metadata, input_batch, metadata)
        if (
            src_sel is None
            or dst_sel is None
            or src_sel.device != device
            or not src_sel.is_contiguous()
            or not dst_sel.is_contiguous()
        ):
            return None
        return src_sel, dst_sel

    def update_persistent(self, persistent_metadata: object, input_batch: InputBatch, metadata: object | None) -> None:
        src_sel, selected = self._validate_for_persistent(persistent_metadata, input_batch, metadata)
        if src_sel is None or selected is None:
            return
        count = src_sel.numel()
        selected[:count].copy_(src_sel)
        if count < selected.numel():
            selected[count:].fill_(-1)
