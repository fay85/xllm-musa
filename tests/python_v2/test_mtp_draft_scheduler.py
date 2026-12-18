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

from __future__ import annotations

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.execution_metadatas.mtp_draft_metadata import (
    MtpDraftMetadata,
    mtp_step_kv_lengths,
)
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import (
    PagedAttentionMetadataBuilder,
)
from xllm.python_v2.platforms.musa.ops.cache import LayerCache


def test_mtp_step_lengths_follow_selected_rows_and_keep_padding_at_one() -> None:
    lengths = torch.tensor([4, 9, 5, 8], dtype=torch.int32)
    selected = torch.tensor([1, -1], dtype=torch.long)

    assert mtp_step_kv_lengths(lengths, selected, 1).tolist() == [10, 1]
    assert mtp_step_kv_lengths(lengths, selected, 2).tolist() == [11, 1]


class _Parameters:
    def __init__(self, selected: torch.Tensor) -> None:
        self.selected_token_idxes = selected


class _Sampling:
    def __init__(self, selected: torch.Tensor, steps: int) -> None:
        self.parameters = _Parameters(selected)
        self.num_draft_steps = steps


def _builder() -> PagedAttentionMetadataBuilder:
    builder = PagedAttentionMetadataBuilder.from_config(
        {
            "n_layers": 1,
            "layer_types": ("full_attention",),
            "n_kv_heads": 1,
            "n_heads": 2,
            "head_dim": 16,
            "tp_size": 1,
            "query_width": 1,
            "max_position_embeddings": 64,
        }
    )
    assert builder is not None
    key = torch.zeros((8, 4, 1, 16), dtype=torch.bfloat16)
    builder.bind_kv_caches([LayerCache(key=key, value=key.clone())])

    seen: list[int] = []

    def fake_scheduler(
        requests: int, kv_seq_lens: torch.Tensor, cu_seqlens: torch.Tensor, max_seq_len: int | None = None
    ) -> torch.Tensor:
        del requests, cu_seqlens, max_seq_len
        seen.append(kv_seq_lens.data_ptr())
        return kv_seq_lens.detach().to(torch.int32).clone()

    builder._build_graph_scheduler = fake_scheduler
    builder._seen = seen
    return builder


def _batch(sampling: object, lengths: tuple[int, ...]) -> InputBatch:
    rows = len(lengths)
    return InputBatch(
        input_ids=torch.zeros(rows, dtype=torch.int64),
        positions=torch.arange(rows),
        num_reqs=rows,
        num_tokens=rows,
        num_scheduled_tokens=(1,) * rows,
        num_computed_tokens=tuple(length - 1 for length in lengths),
        query_start_loc=tuple(range(rows + 1)),
        is_prefilling=(False,) * rows,
        num_tokens_after_padding=rows,
        sampling=sampling,
    )


def _view(lengths: tuple[int, ...]) -> AttentionMetadataView:
    rows = len(lengths)
    return AttentionMetadataView(
        slot_mapping=torch.arange(rows, dtype=torch.int32),
        block_table=torch.zeros((rows, 4), dtype=torch.int32),
        kv_seq_lens=torch.tensor(lengths, dtype=torch.int32),
        linear_state_indices=None,
        q_cu_seq_lens=torch.arange(rows + 1, dtype=torch.int32),
        kv_seq_lens_host_values=lengths,
    )


def test_mtp_graph_keeps_a_scheduler_for_each_later_step() -> None:
    lengths = (4, 9, 5, 8)
    builder = _builder()
    captured = builder.allocate_persistent(_batch(MtpDraftMetadata(torch.tensor([1, 3]), 3), lengths), _view(lengths))

    assert captured.graph_scheduler is not None
    assert captured.graph_scheduler.numel() == 4
    assert len(captured.draft_step_lengths) == 2
    assert len(captured.draft_step_schedulers) == 2
    assert all(scheduler.numel() == 2 for scheduler in captured.draft_step_schedulers)
    for scheduler in captured.draft_step_schedulers:
        assert scheduler.data_ptr() != captured.graph_scheduler.data_ptr()

    replay = _batch(_Sampling(torch.tensor([1]), 3), lengths)
    builder.update_persistent(captured, replay, _view(lengths))

    assert captured.draft_step_lengths[0].tolist() == [10, 1]
    assert captured.draft_step_lengths[1].tolist() == [11, 1]
    assert captured.draft_step_schedulers[0].tolist() == [10, 1]
    assert captured.draft_step_schedulers[1].tolist() == [11, 1]
    assert captured.graph_scheduler.tolist() == [4, 9, 5, 8]
    assert builder._seen[-2:] == [lengths.data_ptr() for lengths in captured.draft_step_lengths]


def test_decode_graph_without_mtp_has_no_draft_step_schedulers() -> None:
    lengths = (4, 9)
    captured = _builder().allocate_persistent(_batch(None, lengths), _view(lengths))

    assert captured.graph_scheduler is not None
    assert captured.draft_step_lengths == ()
    assert captured.draft_step_schedulers == ()
