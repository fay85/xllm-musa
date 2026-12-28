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

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.model_executor.model_input import DpExecutionContext, ModelInput
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.execution_metadatas.mtp_draft_metadata import (
    MtpDraftMetadata,
    mtp_step_kv_lengths,
)
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import (
    PagedAttentionMetadata,
    PagedAttentionMetadataBuilder,
)
from xllm.python_v2.platforms.musa.execution_metadatas.qsa_metadata import QsaMetadata, QsaMetadataBuilder
from xllm.python_v2.platforms.musa.models.qwen4 import Qwen4Config, Qwen4Model
from xllm.python_v2.platforms.musa.models.speculative.qwen4_mtp import Qwen4MtpForCausalLM
from xllm.python_v2.platforms.musa.ops.attention.qsa import QsaIndexer, hybrid_qsa_prefill
from xllm.python_v2.platforms.musa.ops.cache import LayerCache, Qwen4LayerCache
from xllm.python_v2.platforms.musa.ops.rotary import PartialRotaryEmbedding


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

    def fake_scheduler(
        kv_seq_lens: torch.Tensor, cu_seqlens: torch.Tensor, max_seq_len: int | None = None
    ) -> torch.Tensor:
        del cu_seqlens, max_seq_len
        return kv_seq_lens.clone()

    builder._build_graph_scheduler = fake_scheduler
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
    lengths = (6, 7, 8, 9, 1, 1, 5, 8)
    builder = _builder()
    batch = _batch(MtpDraftMetadata(torch.tensor([3, 7]), 3), lengths)
    captured = builder.allocate_persistent(batch, _view(lengths))
    captured.graph_scheduler_usage.packed = True
    later = replace(captured, graph_scheduler=captured.draft_step_schedulers[-1])
    assert later.consume_graph_scheduler() is captured.draft_step_schedulers[-1]

    replay = _batch(_Sampling(torch.tensor([3]), 3), lengths)
    builder.update_persistent(captured, replay, _view(lengths))

    assert captured.draft_step_schedulers[0].tolist() == [10, 1]
    assert captured.draft_step_schedulers[1].tolist() == [11, 1]
    torch.testing.assert_close(captured.graph_scheduler, torch.tensor(lengths, dtype=torch.int32))
    step_addresses = [step.data_ptr() for step in captured.draft_step_lengths]

    QsaMetadata({}, 4, sparse=True).prepare_decode(captured)
    replay = _batch(_Sampling(torch.tensor([2, -1], dtype=torch.int32), 3), lengths)
    builder.update_persistent(captured, replay, _view(lengths))

    assert [step.tolist() for step in captured.draft_step_lengths] == [[9, 1], [10, 1]]
    assert [step.data_ptr() for step in captured.draft_step_lengths] == step_addresses
    assert captured.draft_step_schedulers[0].tolist() == [10, 1]
    assert captured.draft_step_schedulers[1].tolist() == [11, 1]

    packed = builder.allocate_persistent(batch, _view(lengths))
    packed.graph_scheduler_usage.packed = True
    with patch.object(builder, "_build_graph_scheduler") as rebuild:
        for rows, expected in (([3, 7], [[10, 9], [11, 10]]), ([2, -1], [[9, 1], [10, 1]])):
            replay = _batch(_Sampling(torch.tensor(rows), 3), lengths)
            builder.update_persistent(packed, replay, _view(lengths))
            assert [step.tolist() for step in packed.draft_step_lengths] == expected
        rebuild.assert_not_called()


def test_qwen4_tp_draft_selects_sparse_graph_with_idle_dp_peer() -> None:
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device required")
    pytest.importorskip("xllm_export")
    model = Qwen4MtpForCausalLM(
        {
            "device": "musa:0",
            "dtype": "bfloat16",
            "hidden_size": 256,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "num_experts": 8,
            "vocab_size": 128,
            "max_position_embeddings": 4096,
            "tp_size": 2,
            "dp_size": 2,
        }
    )
    lengths = (2044, 2045, 2046, 2047)
    batch = _batch(MtpDraftMetadata(torch.tensor([3]), 3), lengths)
    inputs = ModelInput(
        batch.input_ids,
        batch.positions,
        batch,
        metadata=_view(lengths),
        dp_context=DpExecutionContext((4, 0), (True, False)),
    )
    assert model.graph_warmup_variants(inputs) == (0, 1)
    assert model.can_execute_graph(inputs) and model.graph_variant(inputs) == 1
    single = replace(inputs, input_batch=replace(batch, sampling=None))
    assert model.can_execute_graph(single) and model.graph_variant(single) == 0


def _qsa_indexer(device: torch.device, dtype: torch.dtype) -> QsaIndexer:
    cfg = Qwen4Config(
        hidden_size=128,
        n_layers=1,
        n_heads=1,
        n_kv_heads=1,
        head_dim=256,
        intermediate_size=128,
        vocab_size=32,
        layer_types=("full_attention",),
    )
    rotary = PartialRotaryEmbedding(128, 64, 4096, cfg.rope_theta, dtype, device)
    indexer = QsaIndexer(cfg, 0, dtype, device, rotary)
    indexer.index_qk_proj.weight.fill_(0.125)
    indexer.k_layernorm.weight.zero_()
    indexer.q_layernorm.weight.zero_()
    return indexer


@torch.no_grad()
def test_qsa_recursive_decode_uses_selected_lengths_across_sparse_boundary() -> None:
    indexer = _qsa_indexer(torch.device("cpu"), torch.float32)
    lengths = mtp_step_kv_lengths(torch.tensor([9, 10, 2047, 2048]), torch.tensor([1, 3]), 1)
    keys = torch.zeros(34, 128, 1, 256)
    values = torch.ones_like(keys)
    values.flatten(0, 1)[11:2176].zero_()
    meta = PagedAttentionMetadata(
        caches={0: (keys, values)},
        slot_mapping=torch.tensor([10, 2176 + 2048]),
        block_table=torch.arange(34).view(2, 17),
        kv_seq_lens=lengths,
        cu_seqlens=torch.arange(3),
        query_lengths=(1, 1),
        kv_lengths=None,
        max_query_len=1,
        max_seq_len=2050,
        is_prefill=False,
    )
    qsa = QsaMetadata({0: torch.zeros(34, 128, 1, 128)}, 4)
    projection = indexer.update_cache(torch.zeros(2, 128), meta, qsa)
    query = torch.zeros(2, 1, 256)
    output = indexer(lengths - 1, meta, projection, qsa, (query, query, torch.ones_like(query), query))
    assert meta.kv_lengths == (11, 2049)
    torch.testing.assert_close(output, torch.full_like(query, 0.5))
    cached = indexer(lengths - 1, meta, projection, qsa, (query, query, query, query), kv_cache_written=True)
    torch.testing.assert_close(cached, output)
    assert values.flatten(0, 1)[meta.slot_mapping].eq(1).all()


@torch.no_grad()
def test_qsa_draft_prefix_finalizes_like_serial_writes() -> None:
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device required")
    pytest.importorskip("xllm_export")
    device = torch.device("musa:0")
    indexer = _qsa_indexer(device, torch.bfloat16)
    builder = QsaMetadataBuilder({"n_layers": 1, "layer_types": ["full_attention"], "is_draft_engine": True})
    cache = torch.zeros(1, 128, 1, 128, device=device, dtype=torch.bfloat16)
    builder.bind_kv_caches([Qwen4LayerCache(key=cache, index=cache)])
    hidden = torch.ones(2, 128, device=device, dtype=torch.bfloat16)
    hidden[1].fill_(-0.5)

    def store(slots: tuple[int, ...]) -> None:
        lengths = tuple(slot + 1 for slot in slots)
        qsa = builder.build(_batch(None, lengths), _view(lengths))
        rows = len(slots)
        meta = PagedAttentionMetadata(
            caches={},
            slot_mapping=torch.tensor(slots, device=device, dtype=torch.int32),
            block_table=None,
            kv_seq_lens=torch.tensor(lengths, device=device, dtype=torch.int32),
            cu_seqlens=torch.arange(rows + 1, device=device, dtype=torch.int32),
            query_lengths=(1,) * rows,
            kv_lengths=lengths,
            max_query_len=1,
            max_seq_len=max(lengths),
            is_prefill=False,
        )
        indexer.update_cache(hidden.narrow(0, slots[0] - 2, rows), meta, qsa)

    store((2,))
    store((3,))
    expected = cache.clone()
    assert expected[0, 3].count_nonzero() > 0
    cache.zero_()
    store((2, 3))
    torch.testing.assert_close(cache, expected, rtol=0, atol=0)

    cfg = replace(indexer.cfg, hidden_size=2048, n_heads=16, n_kv_heads=2, num_experts=8)
    model = Qwen4Model(cfg, cache.dtype, device)
    for param in model.parameters():
        param.fill_(0.01)
    model.layers[0].mlp.gate_up.fill_(0.01)
    model.layers[0].mlp.down.fill_(0.01)
    keys = cache.new_zeros(17, 128, 2, 256)
    values = torch.zeros_like(keys)
    slot = torch.tensor([2048], device=device, dtype=torch.int32)
    pages = torch.arange(17, device=device, dtype=torch.int32)[None]
    meta = PagedAttentionMetadata(
        {0: (keys, values)}, slot, pages, slot + 1, slot.new_tensor([0, 1]), (1,), None, 1, 2049, False
    )
    qsa = QsaMetadata({0: cache.new_zeros(17, 128, 1, 128)}, 4, sparse=True)
    context = ForwardContext({PagedAttentionMetadata: meta, QsaMetadata: qsa})
    with set_forward_context(context), patch(f"{QsaIndexer.__module__}.reshape_paged_cache") as write:
        assert model(slot.new_zeros(1), slot).isfinite().all()
        write.assert_not_called()
    assert qsa.complete.tolist() == [512] and keys[-1, 0].any() and values[-1, 0].any()

    positions = torch.arange(2046, 2050, device=device, dtype=torch.int32)
    verify = replace(
        meta,
        slot_mapping=positions,
        kv_seq_lens=slot.new_tensor([2050]),
        cu_seqlens=slot.new_tensor([0, 4]),
        query_lengths=(4,),
        max_query_len=4,
        max_seq_len=2050,
    )
    eager = QsaMetadata(qsa.index, 4)
    with set_forward_context(ForwardContext({PagedAttentionMetadata: verify, QsaMetadata: eager})):
        result = model(torch.zeros_like(positions), positions)
    torch.testing.assert_close(eager.row_lengths, positions + 1)
    assert eager.complete.tolist() == [511, 512, 512, 512]
    graph = QsaMetadata(qsa.index, 4, sparse=True)
    with set_forward_context(ForwardContext({PagedAttentionMetadata: verify, QsaMetadata: graph})):
        expected = model(torch.zeros_like(positions), positions)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)

    caches = tuple(pool.repeat(8, 1, 1, 1).normal_() for pool in (keys, values))
    indices = {0: qsa.index[0].repeat(8, 1, 1, 1).normal_()}
    hidden = cache.new_empty(8, 4, cfg.hidden_size).normal_()

    def attend(requests: tuple[int, ...], width: int) -> torch.Tensor:
        lengths = slot.new_tensor([2048 + request % 2 for request in requests])
        tokens = lengths[:, None] + torch.arange(-width, 0, device=device, dtype=slot.dtype)
        offsets = slot.new_tensor(requests)[:, None] * 17
        batch = replace(
            verify,
            caches={0: caches},
            slot_mapping=(offsets * 128 + tokens).flatten(),
            block_table=(pages + offsets).contiguous(),
            kv_seq_lens=lengths,
            cu_seqlens=torch.arange(len(requests) + 1, device=device, dtype=slot.dtype) * width,
            query_lengths=(width,) * len(requests),
            max_query_len=width,
            max_seq_len=2048 + max(request % 2 for request in requests),
            schedulers={},
        )
        states = torch.cat([hidden[index, :width] for index in requests])

        def run():
            selection = QsaMetadata(indices, 4, sparse=batch.max_seq_len > 2048)
            if width == 4 and len(requests) == 2:
                selection.dense_request = requests.index(0)
            elif len(requests) > 1:
                selection.prepare_mixed_decode(batch, cfg.indexer_budget)
            with set_forward_context(ForwardContext({PagedAttentionMetadata: batch, QsaMetadata: selection})):
                return model.layers[0].self_attn(tokens.flatten(), states)

        result = run()
        if len(requests) == 4:
            batch.reset_step()
            replay = torch.musa.MUSAGraph()
            with torch.musa.graph(replay):
                captured = run()
            captured.fill_(torch.nan)
            replay.replay()
            torch.testing.assert_close(captured, result, rtol=0, atol=0)
            for tensor in (
                lengths,
                tokens,
                batch.slot_mapping.view(len(requests), width),
                batch.block_table,
                states.view(len(requests), width, -1),
            ):
                tensor.copy_(tensor.flip(0))
            replay.replay()
            torch.testing.assert_close(
                captured, result.view(len(requests), width, -1).flip(0).flatten(0, 1), rtol=0, atol=0
            )
        return result

    for width in (4, 1):
        singles = [attend((index,), width) for index in range(8)]
        for order in ((0, 1), (1, 0), (0, 1, 2), (3, 2, 1, 0), tuple(range(8))):
            torch.testing.assert_close(
                attend(order, width), torch.cat([singles[index] for index in order]), rtol=0, atol=0
            )

    prefix_keys = cache.new_zeros(17, 128, 1, 256)
    prefix_values = torch.zeros_like(prefix_keys)
    prefix_values.flatten(0, 1)[2046:2050] = 2048
    prefill = replace(verify, caches={0: (prefix_keys, prefix_values)}, is_prefill=True, schedulers={})
    mixed = hybrid_qsa_prefill(
        cache.new_zeros(4, 8, 256),
        prefix_keys.flatten(0, 1)[2046:2050],
        prefix_values.flatten(0, 1)[2046:2050],
        cache.new_zeros(4, 4, 128),
        qsa.index[0],
        prefill,
        0,
        plan=qsa.prepare_prefill(prefill, 2048),
        scale=0.0625,
    )
    expected_means = (2048 * torch.arange(1, 5) / torch.arange(2047, 2051)).bfloat16()
    torch.testing.assert_close(mixed.cpu(), expected_means[:, None, None].expand_as(mixed), rtol=0, atol=0)

    lengths = torch.arange(5, 13, device=device, dtype=torch.int32)
    table = lengths[:, None].repeat(1, 3)
    pages, slots, held = torch.empty_like(table), torch.empty_like(lengths), torch.empty_like(lengths)
    steps = lengths.new_empty(2, 2)
    for rows in (8, 4):
        torch.ops.xllm_ops.qwen4_update_paged_decode_metadata(
            table[:rows], lengths[:rows] - 1, lengths[:rows], pages, slots, held, 1
        )
        selected = lengths.new_tensor([3, 6][: rows // 4])
        torch.ops.xllm_ops.qwen4_update_mtp_draft_step_lengths(held, selected, steps)
        assert steps.tolist() == ([[9, 12], [10, 13]] if rows == 8 else [[9, 1], [10, 1]])
    assert held.tolist() == [5, 6, 7, 8, 1, 1, 1, 1]
    assert slots.tolist() == [4, 5, 6, 7, -1, -1, -1, -1]
    torch.testing.assert_close(pages[:4], table[:4])
    assert pages[4:].count_nonzero() == 0
