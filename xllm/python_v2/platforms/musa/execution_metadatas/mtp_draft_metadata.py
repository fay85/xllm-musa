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

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.ops.cache import normalize_layer_caches


def mtp_draft_selection(input_batch: InputBatch) -> tuple[torch.Tensor, int] | None:
    """Selected repair/current rows and the configured draft width, when present."""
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


def mtp_step_kv_lengths(kv_seq_lens: torch.Tensor, selected_rows: torch.Tensor, step: int) -> torch.Tensor:
    """KV lengths for one later draft step. Invalid rows stay at length 1."""
    valid = selected_rows >= 0
    base = kv_seq_lens.index_select(0, selected_rows.clamp_min(0))
    return torch.where(valid, base + step, 1)


@dataclass
class MtpDraftMetadata:
    selected_rows: torch.Tensor | None
    num_steps: int
    max_seq_len: int = 0


class MtpDraftMetadataBuilder:
    metadata_type = MtpDraftMetadata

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
        self._last_selected_count: dict[int, int] = {}

    def bind_kv_caches(self, caches: Sequence[object]) -> None:
        key = next(cache.key for cache in normalize_layer_caches(caches) if cache.key is not None)
        self._page_size = key.shape[1]

    def build(self, input_batch: InputBatch, metadata: object | None) -> MtpDraftMetadata:
        sampling = input_batch.sampling
        if sampling is None:
            return MtpDraftMetadata(None, 1)
        if isinstance(sampling, MtpDraftMetadata):
            selected, steps = sampling.selected_rows, sampling.num_steps
        else:
            if not sampling.is_unconstrained_greedy or sampling.return_confidence:
                raise ValueError("Recursive MTP requires unconstrained greedy draft sampling")
            selected, steps = sampling.parameters.selected_token_idxes, sampling.num_draft_steps
        if (
            selected is None
            or selected.ndim != 1
            or selected.dtype not in (torch.int32, torch.int64)
            or selected.numel() * 2 != input_batch.num_tokens
        ):
            raise ValueError("Recursive MTP requires one current row per repair/current pair")
        if steps != self.num_steps:
            raise ValueError("Recursive MTP step count must match the configured proposal width")
        if not isinstance(metadata, AttentionMetadataView) or metadata.block_table is None:
            raise ValueError("Recursive MTP requires a paged decode block table")
        lengths = metadata.kv_seq_lens_host_values
        if not lengths or len(lengths) != input_batch.num_tokens or self._page_size <= 0:
            raise ValueError("Recursive MTP requires bound caches and per-row host KV lengths")
        max_cover = min(self._max_model_len, metadata.block_table.shape[1] * self._page_size)
        if max_cover <= 0 or max(lengths) > self._max_model_len:
            raise ValueError("Recursive MTP block table must cover every draft step")
        maximum = min(max(lengths) + steps - 1, max_cover)
        return MtpDraftMetadata(selected.to(device=input_batch.input_ids.device, dtype=torch.long), steps, maximum)

    def allocate_persistent(self, input_batch: InputBatch, metadata: object | None) -> MtpDraftMetadata:
        source = self.build(input_batch, metadata)
        if source.selected_rows is None:
            return source
        rows = input_batch.num_tokens_after_padding
        if rows % 2:
            raise ValueError("Recursive MTP graph capacity must contain complete repair/current pairs")
        return MtpDraftMetadata(source.selected_rows.new_full((rows // 2,), -1), source.num_steps, self._max_model_len)

    def update_persistent(self, persistent_metadata: object, input_batch: InputBatch, metadata: object | None) -> None:
        if not isinstance(persistent_metadata, MtpDraftMetadata):
            raise TypeError("Recursive MTP received invalid graph metadata")
        sampling = input_batch.sampling
        if sampling is None:
            src_selected, steps = None, 1
        elif isinstance(sampling, MtpDraftMetadata):
            src_selected, steps = sampling.selected_rows, sampling.num_steps
        else:
            if not sampling.is_unconstrained_greedy or sampling.return_confidence:
                raise ValueError("Recursive MTP requires unconstrained greedy draft sampling")
            src_selected, steps = sampling.parameters.selected_token_idxes, sampling.num_draft_steps
        selected = persistent_metadata.selected_rows
        if (selected is None) != (src_selected is None) or persistent_metadata.num_steps != steps:
            raise ValueError("MTP graph sampling mode must match capture")
        if selected is not None:
            assert src_selected is not None
            if (
                src_selected.ndim != 1
                or src_selected.dtype not in (torch.int32, torch.int64)
                or src_selected.numel() * 2 != input_batch.num_tokens
            ):
                raise ValueError("Recursive MTP requires one current row per repair/current pair")
            count = src_selected.numel()
            if count > selected.numel():
                raise ValueError("MTP selected-row count exceeds graph capacity")
            state_key = id(persistent_metadata)
            prev_count = self._last_selected_count.get(state_key, -1)
            if count == selected.numel():
                selected.copy_(src_selected)
            else:
                selected[:count].copy_(src_selected)
                if prev_count == -1 or count < prev_count:
                    selected[count:].fill_(-1)
            self._last_selected_count[state_key] = count
