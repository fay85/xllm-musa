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
"""Bind only the DSpark drafter's own SWA ring tables and cache tensors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.models.speculative.deepseek_v41_dspark import (
    DeepseekV41DsparkConfig,
    DsparkSwaMetadata,
    bind_dspark_swa_caches,
)


class DsparkSwaMetadataBuilder:
    metadata_type = DsparkSwaMetadata

    def __init__(self, cfg: DeepseekV41DsparkConfig) -> None:
        self.cfg = cfg
        self._caches: tuple[torch.Tensor, ...] = ()

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> DsparkSwaMetadataBuilder:
        return cls(DeepseekV41DsparkConfig.from_dict(config))

    def bind_kv_caches(self, caches: Sequence[object]) -> None:
        self._caches = bind_dspark_swa_caches(caches, self.cfg.n_draft_layers, self.cfg.head_dim)

    def build(self, input_batch: InputBatch, metadata: object | None) -> DsparkSwaMetadata:
        if metadata is None or not bool(getattr(metadata, "use_dflash_proposal_attention", False)):
            raise ValueError("DSV4.1 DSpark needs block-diffusion proposal metadata")
        has_kv_shard = getattr(metadata, "has_kv_shard", False)
        if callable(has_kv_shard):
            has_kv_shard = has_kv_shard()
        kv_split_size = getattr(metadata, "kv_split_size", 1)
        if callable(kv_split_size):
            kv_split_size = kv_split_size()
        if bool(has_kv_shard) or int(kv_split_size) > 1:
            raise NotImplementedError(
                "python_v2 does not support DCP KV-shard metadata; refusing to silently "
                "ignore local slot mapping or KV shard rank"
            )
        if not self._caches:
            raise RuntimeError("DSV4.1 DSpark caches must be bound before the proposal")
        widths = input_batch.num_scheduled_tokens
        positions = input_batch.positions
        draft_tables = getattr(metadata, "multi_block_tables", ())
        table = draft_tables[0] if draft_tables else None
        if not widths or len(set(widths)) != 1 or not 1 <= widths[0] <= self.cfg.proposal_width:
            raise ValueError("DSV4.1 DSpark requires a uniform, non-empty proposal query width")
        if len(widths) > 64 or positions.ndim != 1 or positions.numel() != len(widths) * widths[0]:
            raise ValueError("DSV4.1 DSpark proposal positions disagree with its request layout")
        if table is None or table.ndim != 2 or table.size(0) != len(widths):
            raise ValueError("DSV4.1 DSpark requires one SWA block-table row per request")
        if table.dtype not in (torch.int32, torch.int64) or positions.dtype not in (torch.int32, torch.int64):
            raise ValueError("DSV4.1 DSpark requires integer SWA indices and positions")
        for cache in self._caches:
            if cache.device != positions.device or table.size(1) * cache.size(1) < self.cfg.window_size:
                raise ValueError("DSV4.1 DSpark SWA cache device or page geometry does not match the proposal")
        # The C++ row builder's first query position is the context length before this anchor/noise block.
        previous = positions.view(-1, widths[0])[:, 0].to(torch.int64).contiguous()
        sampling = input_batch.sampling
        allow_tree = bool(getattr(sampling, "allow_tree_proposal", False))
        tree_verify = allow_tree or bool(getattr(metadata, "dsv41_tree_verify", False))
        return_draft_logits = bool(getattr(sampling, "return_draft_logits", False)) if sampling is not None else False
        enable_probabilistic_draft = (
            bool(getattr(sampling, "enable_probabilistic_draft", False)) if sampling is not None else False
        )
        fused_linear_draft = (
            not tree_verify
            and sampling is not None
            and not return_draft_logits
            and not enable_probabilistic_draft
        ) or bool(getattr(metadata, "dsv41_fused_linear_draft", False))
        raw_suffix = getattr(metadata, "suffix_draft_tokens", None)
        if not raw_suffix:
            suffix_draft_tokens: tuple[int, ...] = ()
        elif isinstance(raw_suffix, tuple):
            suffix_draft_tokens = raw_suffix
        else:
            suffix_draft_tokens = tuple(raw_suffix)
        is_graph_warmup = bool(getattr(metadata, "is_graph_warmup", False))
        return DsparkSwaMetadata(
            self._caches,
            table.to(positions.device, non_blocking=True).contiguous(),
            previous,
            widths[0],
            tree_verify,
            fused_linear_draft,
            suffix_draft_tokens,
            is_graph_warmup,
        )

    def allocate_persistent(self, input_batch: InputBatch, metadata: object | None) -> object:
        raise NotImplementedError("DSV4.1 DSpark SWA graph capture is not supported on the eager route")

    def update_persistent(self, persistent_metadata: object, input_batch: InputBatch, metadata: object | None) -> None:
        raise NotImplementedError("DSV4.1 DSpark SWA graph replay is not supported on the eager route")
