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

import sys
from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.deepseek_v41_verify_replay import (
    Dsv41Q6Graphs,
    PreparedEngram,
    StagedCompressedLayer,
    StagedSwaLayer,
    VerifyGraphCapacity,
    try_live_graph,
)
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
    DeepseekV41AttentionMetadataBuilder,
    DeepseekV41AttentionStep,
    Dsv41PrefillShard,
)
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_tree import Dsv41TreeVerify
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_verify import (
    Dsv41VerifyCacheJournal,
    pair_pool_rows,
    swa_cache_rows,
)
from xllm.python_v2.platforms.musa.models.deepseek_v41 import DeepseekV41Model
from xllm.python_v2.platforms.musa.models.deepseek_v41_attention import (
    DeepseekV41Attention,
    dequantize_attention_weight,
)
from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops


def test_q6_indexer_shard_requires_static_ipc_graph() -> None:
    graphs = Dsv41Q6Graphs(supported_device=True)
    assert graphs.enabled is True
    assert graphs.shard_indexer is True
    graphs_off = Dsv41Q6Graphs(supported_device=False)
    assert graphs_off.enabled is False
    assert graphs_off.shard_indexer is False


def test_index_head_weights_follow_local_matrix_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    layer = DeepseekV41Attention.__new__(DeepseekV41Attention)
    torch.nn.Module.__init__(layer)
    layer.index_weights_proj = torch.nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    layer._index_head_gemv = True
    layer._index_head_wmma_limit = 128
    hidden = torch.arange(129 * 32, dtype=torch.bfloat16).view(129, 32)

    def project(value: torch.Tensor, weight: torch.Tensor, use_gemv: bool) -> torch.Tensor:
        assert weight is layer.index_weights_proj.weight
        return value[:, :16] if use_gemv else value[:, 16:]

    monkeypatch.setattr(ops, "deepseek_v41_index_projection", project, raising=False)
    torch.testing.assert_close(layer._index_head_weights(hidden[:6]), hidden[:6, :16])
    torch.testing.assert_close(layer._index_head_weights(hidden[:73]), hidden[:73, 16:])
    torch.testing.assert_close(layer._index_head_weights(hidden), layer.index_weights_proj(hidden))
    layer._index_head_wmma_limit = 32
    torch.testing.assert_close(layer._index_head_weights(hidden[:69]), layer.index_weights_proj(hidden[:69]))


def test_small_prefill_preserves_normalized_index_query(monkeypatch: pytest.MonkeyPatch) -> None:
    layer = DeepseekV41Attention.__new__(DeepseekV41Attention)
    torch.nn.Module.__init__(layer)
    layer._skip_verify_qdq = True
    layer._project_query = lambda value, verify: value
    monkeypatch.setattr(ops, "deepseek_v41_block32_qdq", lambda value: (value.round(),))
    normalized = torch.full((385, 32), 0.25)
    query, index = layer._prepare_queries(normalized[:384], verify=False)
    torch.testing.assert_close(query, normalized[:384].round())
    torch.testing.assert_close(index, normalized[:384])
    _, wide = layer._prepare_queries(normalized, verify=False)
    torch.testing.assert_close(wide, normalized.round())
    layer._skip_verify_qdq = False
    _, disabled = layer._prepare_queries(normalized[:73], verify=False)
    torch.testing.assert_close(disabled, normalized[:73].round())


def test_tp8_prefill_normalizes_packed_queries_and_rotates_keys_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.ops.normalization import RMSNorm

    layer = DeepseekV41Attention.__new__(DeepseekV41Attention)
    torch.nn.Module.__init__(layer)
    layer._fused_tp8_rope = True
    layer._prefill_rope_qdq = layer._decode_rope_qdq = False
    layer.q_norm = RMSNorm(8, dtype=torch.bfloat16)
    layer.kv_norm = RMSNorm(4, dtype=torch.bfloat16)
    raw = torch.arange(128 * 12, dtype=torch.bfloat16).reshape(128, 12)
    positions = torch.arange(128)
    table = torch.zeros(128, 4)

    def fused(
        packed: torch.Tensor,
        q_weight: torch.Tensor,
        kv_weight: torch.Tensor,
        pos: torch.Tensor,
        rope: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        torch.testing.assert_close(packed, raw)
        assert q_weight is layer.q_norm.weight and kv_weight is layer.kv_norm.weight
        assert pos is positions and rope is table and eps == layer.q_norm.eps
        return packed[:, :8] + 1, packed[:, 8:] + 2

    monkeypatch.setattr(ops, "deepseek_v41_qkv_norm_rope", fused, raising=False)
    monkeypatch.setattr(ops, "deepseek_v41_rope_table", lambda value, *_args: value + 3)
    query_raw, kv = raw.split((8, 4), dim=1)
    norm, key = layer._normalize_qkv(query_raw, kv, positions, table, skip_qdq=True, verify=False)
    torch.testing.assert_close(norm, query_raw + 1)
    torch.testing.assert_close(key, kv + 2)
    norm, key = layer._normalize_qkv(query_raw, kv, positions, table, skip_qdq=True, verify=True)
    torch.testing.assert_close(norm, layer.q_norm(query_raw))
    torch.testing.assert_close(key, layer.kv_norm(kv) + 3)


def test_prefill_key_uses_fused_rotation_only_for_supported_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    def rotate(key: torch.Tensor, *_args: object) -> torch.Tensor:
        return key + 1

    def fused(key: torch.Tensor, *_args: object) -> torch.Tensor:
        return key + 2

    monkeypatch.setattr(ops, "deepseek_v41_rope_table", rotate)
    monkeypatch.setattr(ops, "deepseek_v41_rope_table_qdq", fused)
    monkeypatch.setattr(ops, "deepseek_v41_block32_qdq", lambda key: (key.round(),))
    key = torch.full((385, 512), 0.25, dtype=torch.bfloat16)
    positions = torch.arange(385)
    table = torch.zeros(385, 64)
    layer = DeepseekV41Attention.__new__(DeepseekV41Attention)
    torch.nn.Module.__init__(layer)
    layer._prefill_rope_qdq = False
    layer._decode_rope_qdq = True
    torch.testing.assert_close(layer._rotate_key(key, positions, table, skip=False), (key + 1).round())
    torch.testing.assert_close(layer._rotate_key(key[:73], positions[:73], table, skip=False), key[:73] + 2)
    layer._prefill_rope_qdq = True
    torch.testing.assert_close(layer._rotate_key(key, positions, table, skip=False), key + 2)
    torch.testing.assert_close(layer._rotate_key(key, positions, table, skip=True), key + 1)


def test_verify_projection_preserves_rope_when_skipping_activation_quantization(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.models import deepseek_v41_attention as attention

    def rotate(value: torch.Tensor, positions: torch.Tensor, table: torch.Tensor, inverse: bool) -> torch.Tensor:
        return value - 1 if inverse else value + 1

    monkeypatch.setattr(ops, "deepseek_v41_rope_table", rotate)
    monkeypatch.setattr(ops, "deepseek_v41_block32_qdq", lambda value: (value.round(),))
    values = torch.tensor([[0.25, 0.75]])
    pos, table = torch.arange(1), torch.empty(0)
    keys = attention._rotation_qdq(values, pos, table, inverse=False, skip=True)
    torch.testing.assert_close(keys, values + 1)
    restored = attention._rotation_qdq(keys, pos, table, inverse=True, skip=True)
    torch.testing.assert_close(restored, values)
    torch.testing.assert_close(attention._rotation_qdq(values, pos, table, inverse=False), keys.round())


def test_verify_output_reduces_one_complete_group_per_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.ops.distributed import communication

    layer = DeepseekV41Attention.__new__(DeepseekV41Attention)
    torch.nn.Module.__init__(layer)
    layer.cfg = SimpleNamespace(tp_rank=5, o_lora_rank=2)
    layer.n_groups = 8
    layer.n_heads = 8
    layer.wo_a = torch.nn.Linear(2, 16, bias=False, dtype=torch.bfloat16)
    layer.wo_b = torch.nn.Linear(16, 3, bias=False, dtype=torch.bfloat16)
    layer.wo_a.weight.data.copy_(torch.eye(2).repeat(8, 1))
    layer.wo_b.weight.data.copy_(torch.arange(48).reshape(3, 16))
    layer._verify_output_weight = layer.wo_b.weight[:, 10:12].contiguous()
    values = torch.arange(96, dtype=torch.bfloat16).view(6, 8, 2)
    partial = torch.nn.functional.linear(values[:, 5], layer._verify_output_weight)
    calls = []

    def reduce_local(value: torch.Tensor) -> None:
        torch.testing.assert_close(value, partial.float())
        calls.append(value.shape)
        value.add_(80)

    monkeypatch.setattr(communication, "tp_all_reduce", reduce_local)
    monkeypatch.setattr(ops, "deepseek_v41_rope_table", lambda value, *_args: value)
    result = layer._project_output(values, torch.arange(6), torch.empty(0), skip_qdq=True)
    torch.testing.assert_close(result, (partial.float() + 80).bfloat16())
    assert calls == [(6, 3)]


def test_verify_h8_matches_local_heads_and_sinks(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.ops.distributed import communication

    layer = DeepseekV41Attention.__new__(DeepseekV41Attention)
    torch.nn.Module.__init__(layer)
    layer.cfg = SimpleNamespace(tp_rank=3, head_dim=2, o_lora_rank=2)
    layer.n_heads = 64
    layer.n_groups = 8
    layer.scale = 0.5
    layer.sink = torch.arange(64, dtype=torch.float32)
    layer.library_path = "h64"
    layer._verify_library = "h8"
    layer._skip_verify_qdq = True
    layer._tail_h8_rows = 128
    layer._tail_h8_max_rows = 512
    layer.q_proj = torch.nn.Linear(2, 128, bias=False)
    layer.q_proj.weight.data.copy_(torch.arange(256).reshape(128, 2))
    layer.wo_a = torch.nn.Linear(16, 16, bias=False)
    layer.wo_a.weight.data.copy_(torch.eye(16))
    layer._verify_output_weight = torch.arange(6, dtype=torch.float32).view(3, 2)
    values = torch.arange(12, dtype=torch.float32).view(6, 2)
    full = layer.q_proj(values).view(6, 64, 2)
    expected = full[:, 24:32]
    seen = []

    def sparse(
        query: torch.Tensor, keys: torch.Tensor, picks: torch.Tensor, sink: torch.Tensor, scale: float, library: str
    ) -> torch.Tensor:
        seen.append((library, sink.tolist()))
        return query

    monkeypatch.setattr(ops, "deepseek_v41_mate_sparse_attention_prepared", sparse)
    picks = torch.empty(6, 64, dtype=torch.int32)
    tail = SimpleNamespace(is_spec_verify=False, shard=None, query_lengths=(128,))
    assert layer._use_tp8_projection(tail, 128)
    tail.query_lengths = (64, 64)
    assert layer._use_tp8_projection(tail, 128)
    tail.query_lengths = (128, 128, 128, 128)
    assert layer._use_tp8_projection(tail, 512)
    tail.query_lengths = (128, 128, 128, 128, 1)
    assert not layer._use_tp8_projection(tail, 513)
    tail.query_lengths = (128, 1)
    assert not layer._use_tp8_projection(tail, 128)
    tail.query_lengths = (128,)
    tail.shard = object()
    assert not layer._use_tp8_projection(tail, 128)
    tail.shard = None
    assert not layer._use_tp8_projection(tail, 127)
    verify = SimpleNamespace(is_spec_verify=True)
    local = layer._project_query(values, verify=layer._use_tp8_projection(verify, len(values)))
    torch.testing.assert_close(layer._sparse_attention(local, values, picks), expected)
    prefill = layer._project_query(values, verify=False)
    torch.testing.assert_close(layer._sparse_attention(prefill, values, picks), full)
    assert seen == [("h8", list(range(24, 32))), ("h64", list(range(64)))]
    monkeypatch.setattr(ops, "deepseek_v41_rope_table", lambda value, *_args: value)
    monkeypatch.setattr(communication, "tp_all_reduce", lambda value: None)
    positions = torch.arange(6)
    reference = layer._project_output(full, positions, torch.empty(0), skip_qdq=True)
    result = layer._project_output(local, positions, torch.empty(0), skip_qdq=True)
    torch.testing.assert_close(result, reference)
    layer._verify_library = ""
    assert not layer._use_tp8_projection(tail, 128)
    torch.testing.assert_close(layer._project_query(values, verify=True), full)


def test_output_projection_restores_padding_after_inverse_rotation(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.models import deepseek_v41_attention as attention

    layer = DeepseekV41Attention.__new__(DeepseekV41Attention)
    torch.nn.Module.__init__(layer)
    layer.n_groups = 1
    layer.cfg = SimpleNamespace(o_lora_rank=2)
    layer.wo_a = torch.nn.Linear(2, 2, bias=False)
    torch.nn.init.eye_(layer.wo_a.weight)
    layer.wo_b = torch.nn.Identity()
    shard = Dsv41PrefillShard(580, 7, 8)
    values = torch.arange(138, dtype=torch.float32).reshape(69, 1, 2)

    def rotate(result: torch.Tensor, positions: torch.Tensor, table: torch.Tensor, inverse: bool) -> torch.Tensor:
        assert inverse and result.size(0) == positions.numel() == 69
        return result + 1

    monkeypatch.setattr(attention.ops, "deepseek_v41_rope_table", rotate)
    monkeypatch.setattr(attention.ops, "deepseek_v41_block32_qdq", lambda value: (value,))
    output = layer._project_output(values, torch.arange(69), torch.empty(0), shard)
    assert output.shape == (73, 2)
    torch.testing.assert_close(output[:69], values[:, 0] + 1)
    assert output[69:].count_nonzero() == 0


def test_prefill_partition_keeps_swa_context_and_limits_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.ops.distributed import communication

    shard = Dsv41PrefillShard(580, 7, 8)
    positions = torch.arange(20352, 20932)
    local = shard.select(positions)
    assert local.shape == (73,)
    assert local[:69].tolist() == list(range(20863, 20932))
    assert local[69:].eq(0).all()
    keys = positions[:, None].float()

    def gather(value: torch.Tensor, *, dim: int, world_size: int) -> torch.Tensor:
        assert value.shape == (73, 1) and dim == 0 and world_size == 8
        return torch.cat((keys[:511], value))

    def picks(pos: torch.Tensor, topk: torch.Tensor | None, start: int, floor: int, window: int,
              offset: int, compressed: int) -> torch.Tensor:
        assert (start, offset, compressed) == (20352, 708, 0)
        return (pos - start + window).reshape(-1, 1)

    writes = []
    monkeypatch.setattr(communication, "tp_all_gather", gather)
    monkeypatch.setattr(ops, "deepseek_v41_paged_ring_read", lambda *args: keys.new_zeros((128, 1)))
    monkeypatch.setattr(ops, "deepseek_v41_swa_prefill_sparse_picks", picks)
    monkeypatch.setattr(ops, "deepseek_v41_scatter_wide_prefill_cache_native", lambda *args: writes.append(args[-1]))
    target = SimpleNamespace(compress_ratio=0, cfg=SimpleNamespace(window_size=128))
    target._sparse_attention = lambda query, rows, choices: rows[choices.flatten()]
    step = DeepseekV41AttentionStep((), torch.tensor([[0]]), {}, (580,), (20932,))
    current = shard.select(keys)
    actual = DeepseekV41Attention._attend_request(
        target, current, current, current, shard.gather(current), positions, positions, SimpleNamespace(swa=keys),
        step, 0, shard=shard,
    )
    torch.testing.assert_close(actual, keys[-69:])
    torch.testing.assert_close(writes[0], keys)

    # The final compressed source runs before replay. The tail spans two ranks
    # and must exclude the four padding rows at the end of rank 7.
    step.shard = shard
    state = step.request_state[0]
    state.source_layer = 20
    state.keys = keys
    state.topk = current[:69]
    state.candidates = current[:69]
    replay = step.prefill_tail(128)
    assert replay.shard is None
    assert replay.request_state[0].keys is keys
    assert replay.request_state[0].source_layer == 20
    torch.testing.assert_close(replay.request_state[0].topk, keys[-128:])
    torch.testing.assert_close(replay.request_state[0].candidates, keys[-128:])
    torch.testing.assert_close(shard.gather_tail(current, 128), keys[-128:])

    def gather_window(value: torch.Tensor, *, dim: int, world_size: int) -> torch.Tensor:
        assert value.shape == (128, 1) and dim == 0 and world_size == 8
        torch.testing.assert_close(value, long_keys[-128:])
        return value.repeat(8, 1)

    monkeypatch.setattr(communication, "tp_all_gather", gather_window)
    long_keys = torch.arange(2051).reshape(-1, 1)
    long_shard = Dsv41PrefillShard(len(long_keys), 7, 8)
    torch.testing.assert_close(long_shard.gather_tail(long_shard.select(long_keys), 128), long_keys[-128:])


def test_partitioned_pair_pool_projects_values_before_padding_is_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops

    hidden = torch.tensor([[1, 2], [3, 4], [0, 0]], dtype=torch.bfloat16)
    packed = torch.tensor([[1, 1], [2, -1]], dtype=torch.bfloat16)
    target = SimpleNamespace(
        compress_ratio=2,
        layer_id=2,
        compressor_kv_gate_bf16=packed,
        compressor_kv=lambda rows: rows[:, :1] * 1.001 + rows[:, 1:],
        compressor_gate=lambda rows: 2 * rows[:, :1] - rows[:, 1:],
    )
    cache = SimpleNamespace(key=hidden, index=hidden, compressor_kv=hidden, compressor_score=hidden, swa=hidden)
    prior = torch.tensor([[5, 1], [6, 3], [9, 2]], dtype=torch.float32)

    def gather(rows: torch.Tensor) -> torch.Tensor:
        assert rows.shape == (3, 2) and rows.dtype == torch.float32
        return torch.cat((prior, rows[:-1]))

    shard = SimpleNamespace(gather=gather)
    collected = []

    def project(value: torch.Tensor, weight: torch.Tensor, out: None, uri: str) -> torch.Tensor:
        assert value is hidden and weight is packed and out is None and uri == "gemm_ops"
        return value.float() @ weight.float().T

    def pool(values: torch.Tensor, scores: torch.Tensor, *args: object) -> tuple[torch.Tensor, torch.Tensor]:
        collected.append((values.flatten().tolist(), scores.flatten().tolist()))
        return values[:0], torch.empty(0, dtype=torch.int64)

    monkeypatch.setattr(ops, "deepseek_v4_gate_bf16_fp32", project)
    monkeypatch.setattr(ops, "deepseek_v41_pair_pool", pool)
    monkeypatch.setattr(ops, "deepseek_v41_paged_gather", lambda *args: hidden)
    rows = torch.arange(5)
    DeepseekV41Attention._publish_compressed(
        target, hidden, rows, hidden, cache, hidden, torch.tensor([[0]]), SimpleNamespace(), 0, 5, shard
    )
    assert collected == [([5, 6, 9, 3, 7], [1, 3, 2, 0, 2])]


def _batch(positions: tuple[int, ...], computed: int) -> InputBatch:
    width = len(positions)
    return InputBatch(
        input_ids=torch.ones(width, dtype=torch.int64),
        positions=torch.tensor(positions),
        num_reqs=1,
        num_tokens=width,
        num_scheduled_tokens=(width,),
        num_computed_tokens=(computed,),
        query_start_loc=(0, width),
        is_prefilling=(False,),
        num_tokens_after_padding=width,
    )


def test_target_metadata_binds_the_scheduler_owned_typed_pools() -> None:
    builder = DeepseekV41AttentionMetadataBuilder((1, 2, 0), (0, 1), head_dim=4, index_dim=2)
    swa = torch.zeros(8, 128, 1, 4, dtype=torch.bfloat16)
    key = torch.empty_like(swa)
    index = torch.empty(8, 128, 1, 2, dtype=torch.bfloat16)
    kv_state = torch.empty(8, 32, 4, dtype=torch.float32)
    score_state = torch.empty_like(kv_state)
    c1 = (key, None, index, None, None, swa, None, None, None, None, None, None)
    c2 = (key, None, index, None, None, swa, kv_state, score_state, None, None, None, None)
    local = (None, None, None, None, None, swa, None, None, None, None, None, None)
    builder.bind_kv_caches((c1, c2, local))
    tables = {
        0: torch.tensor([[3]], dtype=torch.int32),
        1: torch.tensor([[2]], dtype=torch.int32),
    }
    metadata = SimpleNamespace(block_table_for=tables.get, kv_seq_lens_host_values=(17,))
    result = builder.build(_batch((15, 16), 15), metadata)
    assert result.swa_table.item() == 2
    assert result.compressed_tables[1].item() == 3
    assert result.compressed_tables[2].item() == 3
    assert result.caches[0].key.data_ptr() == key.data_ptr()
    assert result.caches[1].compressor_kv.data_ptr() == kv_state.data_ptr()
    assert result.caches[2].swa.data_ptr() == swa.data_ptr()
    assert result.context_lengths == (17,)
    del tables[0]
    with pytest.raises(ValueError, match="block type 0"):
        builder.build(_batch((15, 16), 15), metadata)


def test_prefill_replay_keeps_one_tail_per_request_and_all_compressed_keys() -> None:
    state = DeepseekV41AttentionStep((), torch.empty(3, 1), {}, (7, 2, 5), (21, 12, 5))
    rows = torch.arange(14)
    for local, part in zip(state.request_state, rows.split(state.query_lengths), strict=True):
        local.source_layer = 2
        local.keys = torch.arange(21)
        local.topk = part[:, None]
        local.candidates = part[:, None] + 30

    tail = state.prefill_tail(4)
    assert tail.query_lengths == (4, 2, 4)
    assert tail.context_lengths == state.context_lengths
    assert [local.swa_floor for local in tail.request_state] == [17, 0, 1]
    kept = tail.select_tail(rows, state.query_lengths)
    assert kept.tolist() == [3, 4, 5, 6, 7, 8, 10, 11, 12, 13]
    expected = [0, 0, 0, 3, 4, 5, 6, 7, 8, 0, 10, 11, 12, 13]
    assert tail.pad_tail(kept[:, None], state.query_lengths).flatten().tolist() == expected
    for original, local, part in zip(
        state.request_state, tail.request_state, kept.split(tail.query_lengths), strict=True
    ):
        assert local.keys is original.keys
        assert local.source_layer == 2
        assert torch.equal(local.topk[:, 0], part)
        assert torch.equal(local.candidates[:, 0], part + 30)
    assert state.request_state[0].topk.size(0) == 7
    assert tail.prefill_tail(4) is tail
    state.is_spec_verify = True
    assert state.prefill_tail(4) is state


def test_linear_verify_rejects_tree_positions_before_writing_pages() -> None:
    builder = DeepseekV41AttentionMetadataBuilder((0,), (), head_dim=4, index_dim=2)
    swa = torch.full((8, 128, 1, 4), 7, dtype=torch.bfloat16)
    layer = (None, None, None, None, None, swa, None, None, None, None, None, None)
    builder.bind_kv_caches((layer,))
    tables = {1: torch.tensor([[2]], dtype=torch.int32)}
    metadata = SimpleNamespace(
        block_table_for=tables.get,
        is_spec_verify=True,
        kv_seq_lens_host_values=(17,),
        spec_verify_request_ids=("linear",),
    )
    assert builder.build(_batch((13, 14, 15, 16), 13), metadata).is_spec_verify
    with pytest.raises(NotImplementedError, match="consecutive positions"):
        builder.build(_batch((13, 14, 15, 14), 13), metadata)
    assert swa.eq(7).all()


def test_attention_weight_decodes_raw_scale_bits_and_partial_blocks() -> None:
    source = torch.ones((33, 35), dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    scale = torch.tensor([[0, 127], [128, 126]], dtype=torch.uint8)
    decoded = dequantize_attention_weight(source, scale)
    expected = torch.empty_like(decoded)
    expected[:32, :32] = 2.0**-127
    expected[:32, 32:] = 1.0
    expected[32:, :32] = 2.0
    expected[32:, 32:] = 0.5
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)
    scale[0, 0] = 255
    with pytest.raises(ValueError, match="scale 255"):
        dequantize_attention_weight(source.view(torch.uint8), scale)


def test_linear_verify_commits_cache_inputs_before_bonus_and_restores_the_suffix() -> None:
    builder = DeepseekV41AttentionMetadataBuilder((1, 2), (0, 1), head_dim=1, index_dim=1)
    swa = [torch.full((2, 32, 1), -1, dtype=torch.bfloat16) for _ in range(2)]
    keys = [torch.full((10, 8, 1), -2, dtype=torch.bfloat16) for _ in range(2)]
    indices = [torch.full((10, 8, 1), -3, dtype=torch.bfloat16) for _ in range(2)]
    kv_state = torch.full((2, 32, 1), -4, dtype=torch.float32)
    score_state = torch.full_like(kv_state, -5)
    builder.bind_kv_caches(
        (
            (keys[0], None, indices[0], None, None, swa[0], None, None, None, None, None, None),
            (keys[1], None, indices[1], None, None, swa[1], kv_state, score_state, None, None, None, None),
        )
    )
    starts = (31, 32)
    batch = InputBatch(
        input_ids=torch.arange(12),
        positions=torch.tensor([*range(31, 37), *range(32, 38)]),
        num_reqs=2,
        num_tokens=12,
        num_scheduled_tokens=(6, 6),
        num_computed_tokens=starts,
        query_start_loc=(0, 6, 12),
        is_prefilling=(False, False),
        num_tokens_after_padding=12,
    )
    tables = {
        0: torch.arange(10, dtype=torch.int32).view(2, 5),
        1: torch.tensor([[0], [1]], dtype=torch.int32),
    }
    request_ids = ("first-rejected", "all-accepted")
    step = builder.build(
        batch, SimpleNamespace(block_table_for=tables.get, is_spec_verify=True, spec_verify_request_ids=request_ids)
    )
    assert step.verify is not None
    for layer, ratio in enumerate((1, 2)):
        model_attention = SimpleNamespace(owns_compressor=True, compress_ratio=ratio)
        for request, start in enumerate(starts):
            writes = DeepseekV41Attention._verify_cache_rows(
                model_attention, step.caches[layer], step, request, start, 6
            )
            with step.verify.stage(request, writes):
                for offset, pos in enumerate(range(start, start + 6)):
                    swa[layer][request, pos % 32, 0] = offset
                    if (pos + 1) % ratio == 0:
                        group = pos // ratio
                        page = tables[0][request, group // 8]
                        keys[layer][page, group % 8, 0] = offset + 16
                        indices[layer][page, group % 8, 0] = offset + 32
                    if ratio == 2 and pos % 2 == 0:
                        kv_state[request, pos % 32, 0] = offset + 48
                        score_state[request, pos % 32, 0] = offset + 64
        assert swa[layer].eq(-1).all() and keys[layer].eq(-2).all() and indices[layer].eq(-3).all()
    assert kv_state.eq(-4).all() and score_state.eq(-5).all()

    model = SimpleNamespace(_pending_verify=step.verify)
    rejected_gap = torch.tensor([[90, -1, 91, -1, -1, -1], [7, 8, 9, 10, 11, 92]])
    with pytest.raises(ValueError, match="nonempty prefix"):
        DeepseekV41Model.finish_target_verify(model, request_ids, rejected_gap)
    assert all(cache.eq(-1).all() for cache in swa)
    accepted = torch.tensor([[90, -1, -1, -1, -1, -1], [7, 8, 9, 10, 11, 92]])
    DeepseekV41Model.finish_target_verify(model, request_ids, accepted)
    assert model._pending_verify is None
    for layer, ratio in enumerate((1, 2)):
        assert swa[layer][0, 31, 0].item() == 0
        assert swa[layer][0, :31, 0].eq(-1).all()
        assert swa[layer][1, :6, 0].tolist() == list(range(6))
        assert swa[layer][1, 6:, 0].eq(-1).all()
        changed_kv = keys[layer][keys[layer].ne(-2)].sort().values.tolist()
        changed_idx = indices[layer][indices[layer].ne(-3)].sort().values.tolist()
        completed = [0, *(range(6) if ratio == 1 else (1, 3, 5))]
        assert changed_kv == [item + 16 for item in completed]
        assert changed_idx == [item + 32 for item in completed]
    assert kv_state[0].eq(-4).all() and score_state[0].eq(-5).all()
    assert kv_state[1, :6, 0].tolist() == [48, -4, 50, -4, 52, -4]
    assert score_state[1, :6, 0].tolist() == [64, -5, 66, -5, 68, -5]


def test_verify_callback_commits_inference_cache_rows() -> None:
    request_ids = ("inference-cache",)
    journal = Dsv41VerifyCacheJournal(request_ids, widths=(2,))
    with torch.inference_mode():
        cache = torch.full((1, 8, 1), -1.0)
        rows = swa_cache_rows(cache, torch.tensor([0]), start=2, width=2, page_size=8)
        with journal.stage(0, (rows,)):
            cache[0, 2, 0] = 3.0
            cache[0, 3, 0] = 4.0
    assert cache.is_inference()
    assert cache[0, 2:4, 0].tolist() == [-1.0, -1.0]

    model = SimpleNamespace(_pending_verify=journal)
    DeepseekV41Model.finish_target_verify(model, request_ids, torch.tensor([[42, -1]]))
    assert cache[0, 2:4, 0].tolist() == [3.0, -1.0]
    assert model._pending_verify is None


def test_tree_verify_keeps_attention_rows_and_cache_prefixes_on_the_winning_path(monkeypatch: pytest.MonkeyPatch) -> None:
    builder = DeepseekV41AttentionMetadataBuilder((1, 2), (0, 1), head_dim=1, index_dim=1)
    swa = tuple(torch.full((3, 32, 1), -1, dtype=torch.bfloat16) for _ in range(2))
    keys = tuple(torch.full((15, 8, 1), -2, dtype=torch.bfloat16) for _ in range(2))
    indices = tuple(torch.full((15, 8, 1), -3, dtype=torch.bfloat16) for _ in range(2))
    kv_state = torch.full((3, 32, 1), -4, dtype=torch.float32)
    score_state = torch.full_like(kv_state, -5)
    builder.bind_kv_caches(
        (
            (keys[0], None, indices[0], None, None, swa[0], None, None, None, None, None, None),
            (keys[1], None, indices[1], None, None, swa[1], kv_state, score_state, None, None, None, None),
        )
    )
    starts = (31, 32, 33)
    packed_positions = torch.tensor([31, 32, 33, 34, 32, 33, 32, 33, 34, 35, 34, 35, 33, 34, 35, 36, 37, 38])
    input_batch = InputBatch(
        input_ids=torch.arange(18),
        positions=packed_positions,
        num_reqs=3,
        num_tokens=18,
        num_scheduled_tokens=(6, 6, 6),
        num_computed_tokens=starts,
        query_start_loc=(0, 6, 12, 18),
        is_prefilling=(False,) * 3,
        num_tokens_after_padding=18,
    )
    tables = {
        0: torch.arange(15, dtype=torch.int32).view(3, 5),
        1: torch.arange(3, dtype=torch.int32).view(-1, 1),
    }
    request_ids = ("depth-0", "depth-1", "linear")
    metadata = SimpleNamespace(
        is_spec_verify=True,
        dsv41_tree_verify=True,
        spec_verify_request_ids=request_ids,
        block_table_for=tables.get,
    )
    step = builder.build(input_batch, metadata)
    assert step.tree is not None
    prefix_values = ([0, 4], [6, 7, 10, 11], [12, 13, 14])

    def gather(
        cache: torch.Tensor, pages: torch.Tensor, committed: int, visible: torch.Tensor, capacity: int
    ) -> torch.Tensor:
        assert visible.item() == committed
        result = cache.new_full((capacity, 1), -99)
        result[:committed] = cache[pages.flatten().long()].flatten(0, 1)[:committed]
        return result

    def scatter(
        cache: torch.Tensor, pages: torch.Tensor, values: torch.Tensor, positions: torch.Tensor, ratio: int
    ) -> None:
        groups = positions // ratio
        cache[pages.flatten()[groups // 8].long(), groups % 8] = values

    def pool(
        values: torch.Tensor, scores: torch.Tensor, pages: torch.Tensor, kv: torch.Tensor,
        gates: torch.Tensor, start: int, page_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(start, start + len(values))
        even = positions % 2 == 0
        slots = positions[even] % page_size
        kv[pages.item(), slots] = values[even] + 96
        gates[pages.item(), slots] = scores[even] + 128
        return values[~even], positions[~even] - 1

    monkeypatch.setattr(ops, "deepseek_v41_pair_pool", pool)
    monkeypatch.setattr(ops, "deepseek_v41_paged_gather", gather)
    monkeypatch.setattr(ops, "deepseek_v41_paged_scatter_commit", scatter)
    monkeypatch.setattr(ops, "deepseek_v41_rope_fp4_quant", lambda value, *args: value)

    def model_attention(
        hidden: torch.Tensor,
        norm: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        positions: torch.Tensor,
        rope: torch.Tensor,
        cache: SimpleNamespace,
        state: DeepseekV41AttentionStep,
        request: int,
        *,
        context: int,
        local: SimpleNamespace,
        pending_writes: list[tuple[object, torch.Tensor]],
    ) -> torch.Tensor:
        start = starts[request]
        assert positions.tolist() == list(range(start, context))
        assert cache.swa.eq(-1).all()
        assert cache.key.eq(-2).all() and cache.index.eq(-3).all()
        if ratio == 2:
            assert cache.compressor_kv.eq(-4).all() and cache.compressor_score.eq(-5).all()
        swa_pages = state.swa_table[request : request + 1]
        table = state.compressed_tables[ratio][request : request + 1]
        rows = swa_cache_rows(cache.swa, swa_pages, start, len(positions), 32)
        pending_writes.append((rows, key.to(cache.swa.dtype)))
        branch = SimpleNamespace()
        DeepseekV41Attention._publish_compressed(
            target, hidden.bfloat16(), positions, rope, cache, swa_pages, table, branch, start, context,
            pending=pending_writes,
        )
        # Both paths see their own projected tail. The backing pages remain untouched until commit.
        completed = hidden[(positions + 1) % ratio == 0].bfloat16()
        assert branch.keys[: start // ratio].eq(-2).all() and branch.indices[: start // ratio].eq(-3).all()
        torch.testing.assert_close(branch.keys[start // ratio :], completed + 32)
        torch.testing.assert_close(branch.indices[start // ratio :], completed + 64)
        assert cache.key.eq(-2).all() and cache.index.eq(-3).all()
        # Shared compressed state must stay scoped to the same causal path.
        if ratio == 2:
            assert local.source_layer == request and torch.equal(local.keys, hidden)
        local.source_layer = request
        local.keys = hidden
        return hidden.cumsum(dim=0)

    for layer, ratio in enumerate((1, 2)):
        target = SimpleNamespace(
            owns_compressor=True, compress_ratio=ratio, _attend_request=model_attention, layer_id=layer,
            compressor_kv=torch.nn.Identity(), compressor_gate=torch.nn.Identity(),
            compressor_norm=lambda value: value + 32, index_wk=lambda value: value + 32,
            index_k_norm=torch.nn.Identity(),
        )
        target._verify_cache_rows = partial(DeepseekV41Attention._verify_cache_rows, target)
        for request in range(3):
            rows = input_batch.input_ids[request * 6 : (request + 1) * 6, None]
            pos = input_batch.positions[request * 6 : (request + 1) * 6]
            result = DeepseekV41Attention._attend_tree_request(
                target, rows, rows, rows, rows, pos, pos, step.caches[layer], step, request
            )
            expected = ([0, 1, 3, 6, 4, 9], [6, 13, 21, 30, 23, 34], [12, 25, 39, 54, 70, 87])
            assert result.flatten().tolist() == expected[request]
        assert swa[layer].eq(-1).all() and keys[layer].eq(-2).all() and indices[layer].eq(-3).all()
    assert kv_state.eq(-4).all() and score_state.eq(-5).all()
    accepted = torch.tensor([[4, 80, -1, -1, -1, -1], [7, 10, 11, 81, -1, -1], [13, 14, 82, -1, -1, -1]])
    with pytest.raises(ValueError, match="winner"):
        step.tree.finish(request_ids, accepted, torch.tensor([2, 13, 0]))
    assert all(cache.eq(-1).all() for cache in swa)
    step.tree.finish(request_ids, accepted, torch.tensor([2, 14, 0]))

    expected_swa = torch.full_like(swa[0], -1)
    expected_key = [torch.full_like(cache, -2) for cache in keys]
    expected_index = [torch.full_like(cache, -3) for cache in indices]
    expected_kv_state = torch.full_like(kv_state, -4)
    expected_score_state = torch.full_like(score_state, -5)
    for request, (start, values) in enumerate(zip(starts, prefix_values, strict=True)):
        for pos, value in enumerate(values, start):
            expected_swa[request, pos % 32, 0] = value
            if pos % 2 == 0:
                expected_kv_state[request, pos % 32, 0] = value + 96
                expected_score_state[request, pos % 32, 0] = value + 128
            for layer, ratio in enumerate((1, 2)):
                if (pos + 1) % ratio == 0:
                    group = pos // ratio
                    page = tables[0][request, group // 8]
                    expected_key[layer][page, group % 8, 0] = value + 32
                    expected_index[layer][page, group % 8, 0] = value + 64
    for layer in range(2):
        torch.testing.assert_close(swa[layer], expected_swa)
        torch.testing.assert_close(keys[layer], expected_key[layer])
        torch.testing.assert_close(indices[layer], expected_index[layer])
    torch.testing.assert_close(kv_state, expected_kv_state)
    torch.testing.assert_close(score_state, expected_score_state)


def test_batched_tree_limits_causal_paths_per_read() -> None:
    # A depth-1 fork produces two four-row paths in the same fused read.
    requests = tuple(str(idx) for idx in range(33))
    positions = torch.tensor([4, 5, 6, 7, 6, 7]).repeat(33)
    tree = Dsv41TreeVerify(requests, positions, (4,) * 33, (6,) * 33)
    assert [len(batch.paths) for batch in tree.batches] == [64, 2]
    assert tree.batches[1].requests.tolist() == [32, 32]
    assert tree.batches[1].rows.tolist() == [192, 193, 194, 195, 192, 193, 196, 197]


def test_batched_tree_attention_preserves_causal_paths_and_winning_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    # Mix depth 0, depth 1 and a linear plan. Two causal paths share the root.
    positions = torch.tensor([31, 32, 33, 34, 32, 33, 32, 33, 34, 35, 34, 35, 33, 34, 35, 36, 37, 38])
    requests = ("a", "b", "c")
    tree = Dsv41TreeVerify(requests, positions, (31, 32, 33), (6,) * 3)
    table = torch.tensor([[2], [0], [1]], dtype=torch.int32)
    cache = SimpleNamespace(swa=torch.full((3, 32, 1), -1, dtype=torch.bfloat16))
    keys = torch.arange(18, dtype=torch.bfloat16)[:, None]

    def local(value: int, width: int) -> SimpleNamespace:
        return SimpleNamespace(
            source_layer=2, keys=torch.full((6, 1), value), topk=torch.full((width, 1), value, dtype=torch.int32)
        )

    state = SimpleNamespace(
        tree=tree, swa_table=table,
        request_state=(local(10, 4), local(20, 4), local(30, 6)),
        side_state=(local(11, 3), local(21, 4), None),
    )

    def read(
        storage: torch.Tensor, current: torch.Tensor, pages: torch.Tensor, pos: torch.Tensor,
        window: int, compressed: list[torch.Tensor], picks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        width = current.size(0) // len(pages)
        assert torch.all(pos.reshape(-1, width).diff() == 1)
        offsets = pages.flatten().repeat_interleave(width) * storage.size(1)
        for view, selected in zip(compressed, picks.split(width), strict=True):
            assert selected.eq(view[0, 0]).all()
        causal = current.view(-1, width, 1).cumsum(1).flatten(0, 1)
        return causal + picks, picks, offsets + pos.remainder(storage.size(1))

    def scatter(storage: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor) -> None:
        storage.flatten(0, 1).index_copy_(0, slots, rows)

    monkeypatch.setattr(ops, "deepseek_v41_swa_verify_read_batched", read)
    monkeypatch.setattr(ops, "deepseek_v4_scatter_cache", scatter)
    layer = SimpleNamespace(compress_ratio=2, source_layer=2, cfg=SimpleNamespace(window_size=16))
    layer._sparse_attention = lambda query, rows, picks: rows + query
    result = DeepseekV41Attention._attend_tree_batch(layer, keys, keys, positions, cache, state)
    causal = [10, 11, 13, 16, 15, 20, 26, 33, 41, 50, 44, 55, 42, 55, 69, 84, 100, 117]
    assert result.flatten().tolist() == [idx + value for idx, value in enumerate(causal)]
    assert cache.swa.eq(-1).all()
    accepted = torch.tensor([[4, 80, -1, -1, -1, -1], [7, 10, 11, 81, -1, -1], [13, 14, 82, -1, -1, -1]])
    tree.finish(requests, accepted, torch.tensor([2, 14, 0]))
    expected = torch.full_like(cache.swa, -1)
    expected[2, [31, 0], 0] = keys[[0, 4], 0]
    expected[0, :4] = keys[[6, 7, 10, 11]]
    expected[1, 1:4] = keys[12:15]
    torch.testing.assert_close(cache.swa, expected)


def test_packed_tree_read_preserves_branch_selection_and_winning_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    # Mix depth 0, depth 1 and a linear plan. Two causal paths share the root.
    positions = torch.tensor([31, 32, 33, 34, 32, 33, 32, 33, 34, 35, 34, 35, 33, 34, 35, 36, 37, 38])
    requests = ("a", "b", "c")
    tree = Dsv41TreeVerify(requests, positions, (31, 32, 33), (6,) * 3)
    table = torch.tensor([[2], [0], [1]], dtype=torch.int32)
    cache = SimpleNamespace(swa=torch.full((3, 32, 1), -1, dtype=torch.bfloat16))
    keys = torch.arange(18, dtype=torch.bfloat16)[:, None]

    def local(value: int, width: int) -> SimpleNamespace:
        return SimpleNamespace(
            source_layer=2, keys=torch.full((6, 1), value), topk=torch.full((width, 1), value, dtype=torch.int32)
        )

    state = SimpleNamespace(
        tree=tree, swa_table=table,
        request_state=(local(10, 4), local(20, 4), local(30, 6)),
        side_state=(local(11, 3), local(21, 4), None),
    )

    def read(
        storage: torch.Tensor, current: torch.Tensor, pages: torch.Tensor, pos: torch.Tensor,
        window: int, compressed: list[torch.Tensor], picks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert torch.equal(pos, positions) and torch.equal(current, keys)
        assert [view[0, 0].item() for view in compressed] == [10, 11, 20, 21, 30, 30]
        assert picks.flatten().tolist() == [10] * 4 + [11] * 2 + [20] * 4 + [21] * 2 + [30] * 6
        offsets = pages.flatten().repeat_interleave(6) * storage.size(1)
        return current, picks, offsets + pos.remainder(storage.size(1))

    def scatter(storage: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor) -> None:
        storage.flatten(0, 1).index_copy_(0, slots, rows)

    monkeypatch.setattr(ops, "deepseek_v41_swa_verify_read_tree", read)
    monkeypatch.setattr(ops, "deepseek_v4_scatter_cache", scatter)
    layer = SimpleNamespace(compress_ratio=2, source_layer=2, cfg=SimpleNamespace(window_size=16))
    layer._sparse_attention = lambda query, rows, picks: rows + query
    def select(
        hidden: torch.Tensor, normalized: torch.Tensor, pos: torch.Tensor, rope: torch.Tensor, local: SimpleNamespace,
        *, verify: bool,
    ) -> None:
        assert verify
        torch.testing.assert_close(hidden, normalized)
        assert torch.equal(pos, positions[hidden[:, 0].long()])
        local.topk = torch.full((len(pos), 1), local.keys[0, 0].item(), dtype=torch.int32)

    layer.owns_indexer = True
    layer.owns_compressor = False
    layer._select_compressed = select
    layer._verify_cache_rows = partial(DeepseekV41Attention._verify_cache_rows, layer)
    for local_state in (*state.request_state, *state.side_state[:2]):
        local_state.topk = None
    DeepseekV41Attention._prepare_packed_selection(layer, keys, keys, positions, positions, cache, state)
    result = DeepseekV41Attention._attend_packed_tree(layer, keys, keys, positions, cache, state)
    torch.testing.assert_close(result, keys + keys)
    assert cache.swa.eq(-1).all()
    accepted = torch.tensor([[4, 80, -1, -1, -1, -1], [7, 10, 11, 81, -1, -1], [13, 14, 82, -1, -1, -1]])
    tree.finish(requests, accepted, torch.tensor([2, 14, 0]))
    expected = torch.full_like(cache.swa, -1)
    expected[2, [31, 0], 0] = keys[[0, 4], 0]
    expected[0, :4] = keys[[6, 7, 10, 11]]
    expected[1, 1:4] = keys[12:15]
    torch.testing.assert_close(cache.swa, expected)


def test_packed_tree_refresh_reuses_only_matching_branch_selections(monkeypatch: pytest.MonkeyPatch) -> None:
    positions = torch.tensor([8, 9, 10, 11, 9, 10, 9, 10, 11, 12, 13, 14])
    pages = torch.tensor([[1], [0]])

    def branch(value: int, width: int) -> SimpleNamespace:
        return SimpleNamespace(
            source_layer=2, keys=torch.tensor([[value], [value + 1]]), topk=torch.zeros((width, 1), dtype=torch.int32)
        )

    main, side, linear = branch(10, 4), branch(20, 3), branch(30, 6)
    state = SimpleNamespace(
        tree=Dsv41TreeVerify(("a", "b"), positions, (8, 9), (6, 6)),
        swa_table=pages,
        request_state=(main, linear),
        side_state=(side, None),
    )
    refreshed = []

    def fill_window(
        storage: torch.Tensor, current: torch.Tensor, table: torch.Tensor, pos: torch.Tensor,
        window: int, rows: torch.Tensor,
    ) -> torch.Tensor:
        packed = rows.view(2, -1, 1)
        packed[:, :window] = storage[:, :window]
        packed[:, window : window + 6] = current.view(2, 6, 1)
        return table.flatten().repeat_interleave(6) * 8 + pos.remainder(8)

    def refresh(
        storage: torch.Tensor, current: torch.Tensor, table: torch.Tensor, pos: torch.Tensor,
        window: int, rows: torch.Tensor,
    ) -> torch.Tensor:
        refreshed.append(step)
        return fill_window(storage, current, table, pos, window, rows)

    def read(
        storage: torch.Tensor, current: torch.Tensor, table: torch.Tensor, pos: torch.Tensor,
        window: int, compressed: list[torch.Tensor], picks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = current.new_empty((2 * (window + 12), 1))
        slots = fill_window(storage, current, table, pos, window, rows)
        for req in range(2):
            selected = picks[6 * req : 6 * req + 6, 0]
            head, tail = compressed[2 * req : 2 * req + 2]
            rows.view(2, -1, 1)[req, -6:] = torch.cat((head[selected[:4]], tail[selected[4:]]))
        return rows, picks, slots

    def attend(query: torch.Tensor, rows: torch.Tensor, picks: torch.Tensor) -> torch.Tensor:
        packed = rows.view(2, -1, 1)
        window = layer.cfg.window_size
        assert packed[:, :window].eq(-step).all()
        assert picks[:, 0].tolist() == [0] * 4 + [int(step >= 2)] * 2 + [0] * 6
        expected = [10] * 4 + [20 + int(step >= 2)] * 2 + [30 + int(step >= 3)] * 6
        assert packed[:, -6:].flatten().tolist() == expected
        return packed[:, window : window + 6].reshape(12, 1) + query

    monkeypatch.setattr(ops, "deepseek_v41_swa_verify_read_tree", read)
    monkeypatch.setattr(ops, "deepseek_v41_swa_verify_refresh_tree", refresh)
    layer = SimpleNamespace(compress_ratio=2, source_layer=2, cfg=SimpleNamespace(window_size=4), _sparse_attention=attend)
    query = torch.arange(12, dtype=torch.bfloat16)[:, None]
    for step in range(7):
        if step == 2:
            side.topk = torch.ones_like(side.topk)
        if step == 3:
            linear.keys = linear.keys + 1
        if step == 5:
            layer.source_layer = main.source_layer = linear.source_layer = side.source_layer = 3
        if step == 6:
            layer.cfg.window_size = 5
        cache = SimpleNamespace(swa=torch.full((2, 8, 1), -step, dtype=torch.bfloat16))
        result = DeepseekV41Attention._attend_packed_tree(layer, query, query + step, positions, cache, state)
        torch.testing.assert_close(result, query + query + step)
    assert refreshed == [1, 4]


def test_tree_verify_defers_swa_until_the_side_path_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    positions = torch.tensor([31, 32, 33, 34, 32, 33])
    tree = Dsv41TreeVerify(("fork",), positions, (31,), (6,))
    cache = SimpleNamespace(swa=torch.full((1, 32, 1), -1, dtype=torch.bfloat16))
    state = SimpleNamespace(
        tree=tree,
        request_state=(None,),
        side_state=(None,),
        swa_table=torch.tensor([[0]]),
        is_spec_verify=True,
    )
    values = torch.arange(6, dtype=torch.bfloat16)[:, None]
    target = SimpleNamespace(owns_compressor=False, compress_ratio=0, cfg=SimpleNamespace(window_size=16))
    target._verify_cache_rows = partial(DeepseekV41Attention._verify_cache_rows, target)
    target._attend_request = partial(DeepseekV41Attention._attend_request, target)
    target._sparse_attention = lambda query, rows, picks: rows

    def read(
        storage: torch.Tensor, key: torch.Tensor, table: torch.Tensor, pos: torch.Tensor,
        window: int, compressed: torch.Tensor | None, topk: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None, torch.Tensor]:
        assert storage.eq(-1).all()
        return key, None, pos.remainder(32)

    def publish(storage: torch.Tensor, slots: torch.Tensor, keys: torch.Tensor) -> None:
        assert slots.tolist() == [31, 0]
        assert keys.flatten().tolist() == [0, 4]
        storage.flatten(0, 1).index_copy_(0, slots, keys)

    monkeypatch.setattr(ops, "deepseek_v41_swa_verify_read", read)
    monkeypatch.setattr(ops, "deepseek_v4_scatter_cache", publish)
    result = DeepseekV41Attention._attend_tree_request(
        target, values, values, values, values, positions, positions, cache, state, 0
    )
    torch.testing.assert_close(result, values)
    assert cache.swa.eq(-1).all()
    tree.finish(("fork",), torch.tensor([[5, 6, -1, -1, -1, -1]]), torch.tensor([2]))
    assert cache.swa.flatten().tolist() == [4] + [-1] * 30 + [0]


def test_tree_verify_restores_staged_writes_when_attention_raises() -> None:
    tree = Dsv41TreeVerify(("fork",), torch.tensor([8, 9, 10, 11, 9, 10]), (8,), (6,))
    history = torch.arange(8, dtype=torch.int32)
    table = torch.tensor([[0]], dtype=torch.int32)
    writes = swa_cache_rows(history, table, 8, 4, 8)
    with pytest.raises(RuntimeError, match="test attention failure"), tree.journal.stage(0, (writes,)):
        history[:4].fill_(99)
        raise RuntimeError("test attention failure")
    assert history.tolist() == list(range(8))
    with pytest.raises(RuntimeError, match="no staged cache rows"):
        tree.finish(("fork",), torch.tensor([[1, -1, -1, -1, -1, -1]]), torch.tensor([0]))


def test_q6_unified_paged_sqmma_indexer_skips_gather_and_propagates_ced_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = 2
    starts = (16400, 16500)
    positions = (torch.tensor(starts)[:, None] + torch.arange(6)).flatten()
    positions[4:6] = positions[1:3]
    positions[10:12] = positions[7:9]
    tree = Dsv41TreeVerify(("r0", "r1"), positions, starts, (6, 6))
    events: list[tuple[object, ...]] = []

    def fail_gather(*args: object, **kwargs: object) -> torch.Tensor:
        raise AssertionError("paged_gather must not be called on paged SQMMA decode path")

    def fake_scatter_2caches(
        cache_a: torch.Tensor,
        table_a: torch.Tensor,
        vals_a: torch.Tensor,
        cache_b: torch.Tensor,
        table_b: torch.Tensor,
        vals_b: torch.Tensor,
        rows: torch.Tensor,
        rows_ratio: int,
        num_reqs: int,
        rows_per_req: int,
    ) -> None:
        events.append(("scatter", rows.tolist(), rows_ratio, num_reqs, rows_per_req))

    def fake_sqmma(
        query: torch.Tensor,
        index_cache: torch.Tensor,
        block_table: torch.Tensor,
        head_weights: torch.Tensor,
        pos: torch.Tensor,
        committed: int,
        ratio: int,
        cand_mask: torch.Tensor | None,
        num_reqs: int,
    ) -> torch.Tensor:
        events.append(("sqmma", query.size(0), committed, ratio, cand_mask is not None, num_reqs))
        return torch.zeros((query.size(0), committed), dtype=torch.float32)

    def fake_fix(
        local_q: torch.Tensor,
        index_cache: torch.Tensor,
        req_tables: torch.Tensor,
        local_w: torch.Tensor,
        positions_all: torch.Tensor,
        local_scores: torch.Tensor,
        tok0: int,
        local_toks: int,
        per_req_q: int,
        ratio: int,
        committed: int,
        table_req_base: int,
    ) -> None:
        events.append(("fix", tok0, local_toks, per_req_q, ratio, table_req_base))

    def fake_cands(scores: torch.Tensor, visible: torch.Tensor, topk_blocks: int, block_size: int, pos_ratio: int = 0) -> torch.Tensor:
        events.append(("cands", scores.shape, topk_blocks, block_size))
        return torch.ones(scores.shape, dtype=torch.bool)

    def fake_select(
        scores: torch.Tensor, visible: torch.Tensor, topk: int, cand_mask: torch.Tensor | None = None, pos_ratio: int = 0
    ) -> torch.Tensor:
        events.append(("select", scores.shape, topk, cand_mask is not None))
        return torch.zeros((scores.size(0), topk), dtype=torch.int32)

    def fake_rope(tensor: torch.Tensor, pos: torch.Tensor, rope: torch.Tensor, block: int, is_key: bool) -> torch.Tensor:
        return tensor.to(torch.bfloat16)

    monkeypatch.setattr(ops, "deepseek_v41_paged_gather", fail_gather)
    monkeypatch.setattr(ops, "deepseek_v41_w6j_batched_paged_scatter_2caches", fake_scatter_2caches)
    monkeypatch.setattr(ops, "deepseek_v41_sqmma_indexer_score_paged", fake_sqmma)
    monkeypatch.setattr(ops, "deepseek_v41_w8o_tree_2b_fix_idx_scores", fake_fix)
    monkeypatch.setattr(ops, "deepseek_v41_indexer_candidates_native", fake_cands)
    monkeypatch.setattr(ops, "deepseek_v41_indexer_select", fake_select)
    monkeypatch.setattr(ops, "deepseek_v41_rope_fp4_quant", fake_rope)
    monkeypatch.setitem(
        sys.modules,
        "xllm_runtime",
        SimpleNamespace(
            dsv41_b4q6_indexer_ipc_gather=lambda picks: torch.zeros((8 * picks.size(0), picks.size(1)), dtype=torch.int32)
        ),
    )

    cache20 = SimpleNamespace(
        key=torch.zeros((4, 128, 512), dtype=torch.bfloat16),
        index=torch.zeros((4, 128, 128), dtype=torch.bfloat16),
        compressor_kv=None,
        compressor_score=None,
    )
    caches = [SimpleNamespace(key=None, index=None)] * 25
    caches[20] = cache20
    state = SimpleNamespace(
        tree=tree,
        caches=caches,
        compressed_tables={1: torch.zeros((batch, 256), dtype=torch.int64)},
        request_state=[SimpleNamespace(source_layer=-1, indices=None, candidates=None) for _ in range(batch)],
        side_state=[SimpleNamespace(candidates=None) for _ in range(batch)],
    )
    capacity = VerifyGraphCapacity(21504, shard_indexer=True)
    hidden = torch.zeros((batch * 6, 128), dtype=torch.bfloat16)
    for layer_id, owns_comp in ((20, True), (24, False)):
        layer = SimpleNamespace(
            layer_id=layer_id,
            source_layer=20,
            compress_ratio=1,
            owns_compressor=owns_comp,
            _use_paged_sqmma_decode=True,
            _force_paged_sqmma_for_test=True,
            _paged_idx_offsets={},
            cfg=SimpleNamespace(
                tp_rank=5,
                index_topk=512,
                candidate_source_layer_id=20,
                candidate_topk_blocks=2048,
                candidate_block_size=8,
            ),
            compressor_kv=lambda x: x,
            compressor_norm=lambda x: x,
            index_wk=lambda x: x,
            index_k_norm=lambda x: x,
            _prepare_index_query_no_visible=lambda h, q, p, r: (
                torch.zeros((p.numel(), 32, 128), dtype=torch.bfloat16),
                torch.zeros((p.numel(), 32), dtype=torch.bfloat16),
            ),
        )
        layer._paged_index_offsets = DeepseekV41Attention._paged_index_offsets.__get__(layer, SimpleNamespace)
        layer._score_paged_bf16 = DeepseekV41Attention._score_paged_bf16.__get__(layer, SimpleNamespace)
        layer._prepare_unified_graph_selection_paged = (
            DeepseekV41Attention._prepare_unified_graph_selection_paged.__get__(layer, SimpleNamespace)
        )
        DeepseekV41Attention._prepare_unified_graph_selection(
            layer, hidden, hidden, positions, positions, cache20, state, capacity
        )

    assert events == [
        ("scatter", [16400, 16401, 16402, 16403, 16404, 16405, 16500, 16501, 16502, 16503, 16504, 16505], 1, 2, 6),
        ("sqmma", 2, 21504, 1, False, 1),
        ("fix", 10, 2, 6, 1, 1),
        ("cands", (2, 21504), 2048, 8),
        ("select", (2, 21504), 512, False),
        ("sqmma", 2, 21504, 1, True, 1),
        ("fix", 10, 2, 6, 1, 1),
        ("select", (2, 21504), 512, True),
    ]

    # Verify B=1 even 6-rank sharding (q_step=1, ranks 4 and 5 fixup side rows).
    events.clear()
    b1_positions = torch.tensor([16400, 16401, 16402, 16403, 16401, 16402], dtype=torch.int64)
    b1_tree = SimpleNamespace(num_requests=1)
    b1_state = SimpleNamespace(
        tree=b1_tree,
        caches=caches,
        compressed_tables={1: torch.zeros((1, 256), dtype=torch.int64)},
        request_state=[SimpleNamespace(source_layer=-1, indices=None, candidates=None)],
        side_state=[SimpleNamespace(candidates=None)],
    )
    b1_cap = VerifyGraphCapacity(21504, shard_indexer=True)
    b1_hidden = torch.zeros((6, 128), dtype=torch.bfloat16)
    for rank, expect_fix in ((2, False), (4, True)):
        events.clear()
        layer = SimpleNamespace(
            layer_id=20,
            source_layer=20,
            compress_ratio=1,
            owns_compressor=True,
            _use_paged_sqmma_decode=True,
            _force_paged_sqmma_for_test=True,
            _paged_idx_offsets={},
            cfg=SimpleNamespace(
                tp_rank=rank,
                index_topk=512,
                candidate_source_layer_id=20,
                candidate_topk_blocks=2048,
                candidate_block_size=8,
            ),
            compressor_kv=lambda x: x,
            compressor_norm=lambda x: x,
            index_wk=lambda x: x,
            index_k_norm=lambda x: x,
            _prepare_index_query_no_visible=lambda h, q, p, r: (
                torch.zeros((p.numel(), 32, 128), dtype=torch.bfloat16),
                torch.zeros((p.numel(), 32), dtype=torch.bfloat16),
            ),
        )
        layer._paged_index_offsets = DeepseekV41Attention._paged_index_offsets.__get__(layer, SimpleNamespace)
        layer._score_paged_bf16 = DeepseekV41Attention._score_paged_bf16.__get__(layer, SimpleNamespace)
        layer._prepare_unified_graph_selection_paged = (
            DeepseekV41Attention._prepare_unified_graph_selection_paged.__get__(layer, SimpleNamespace)
        )
        DeepseekV41Attention._prepare_unified_graph_selection(
            layer, b1_hidden, b1_hidden, b1_positions, b1_positions, cache20, b1_state, b1_cap
        )
        assert b1_cap.packed_picks is not None and b1_cap.packed_picks.shape == (6, 512)
        assert any(ev[0] == "sqmma" and ev[1] == 1 for ev in events)
        assert any(ev[0] == "fix" and ev[1] == rank and ev[2] == 1 for ev in events) == expect_fix


def test_tree_verify_defers_non_cpu_materialization_until_requests_access() -> None:
    calls = 0
    raw = torch.tensor([8, 9, 10, 11, 9, 10, 20, 21, 22, 23, 22, 23], dtype=torch.int64)

    class _FakeGpuPositions:
        ndim = 1
        shape = raw.shape
        device = SimpleNamespace(type="musa")

        def reshape(self, *shape: int) -> _FakeGpuPositions:
            return self

        def cpu(self) -> torch.Tensor:
            nonlocal calls
            calls += 1
            return raw.reshape(-1, 6)

        def new_tensor(self, data: object, dtype: torch.dtype | None = None) -> torch.Tensor:
            return torch.tensor(data, dtype=dtype)

    tree = Dsv41TreeVerify(("r0", "r1"), _FakeGpuPositions(), (8, 20), (6, 6))
    assert calls == 0
    assert tree.num_requests == 2
    assert tree.starts == (8, 20)
    plans = tree.requests
    assert calls == 1
    assert [(plan.start, plan.depth) for plan in plans] == [(8, 0), (20, 1)]
    assert tree.requests is plans
    assert calls == 1


def test_typed_table_prefers_device_block_table_for() -> None:
    from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import _typed_table

    host_calls = 0
    dev_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)

    def host_fn(block_type: int) -> torch.Tensor:
        nonlocal host_calls
        host_calls += 1
        return dev_table

    class _FakeMeta:
        def device_block_table_for(self, block_type: int) -> torch.Tensor:
            return dev_table

        def block_table_for(self, block_type: int) -> torch.Tensor:
            return host_fn(block_type)

    # On CPU, _typed_table uses block_table_for; with a matching non-CPU device it short-circuits.
    out_cpu = _typed_table(_FakeMeta(), 1, 2, torch.device("cpu"))
    assert host_calls == 1
    assert out_cpu is dev_table
    out_fake_dev = _typed_table(_FakeMeta(), 1, 2, dev_table.device)
    assert torch.equal(out_fake_dev, dev_table)


def test_prefill_shard_packed_tail_transition_gathers_slices_and_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
        Dsv41RequestAttentionState,
    )
    from xllm.python_v2.platforms.musa.ops.distributed import communication

    world = 8
    query_lengths = (150, 80, 200)
    context_lengths = (300, 80, 500)
    total = sum(query_lengths)
    window = 128
    hidden_full = torch.arange(total * 4, dtype=torch.bfloat16).reshape(total, 2, 2)
    ref_topk = [
        torch.arange(ql * 4, dtype=torch.int32).reshape(ql, 4) + req * 1000
        for req, ql in enumerate(query_lengths)
    ]
    ref_cand = [
        ((torch.arange(ql * cl).reshape(ql, cl) + req) % 3 == 0)
        for req, (ql, cl) in enumerate(zip(query_lengths, context_lengths, strict=True))
    ]
    shards = [Dsv41PrefillShard(total, rank, world) for rank in range(world)]
    local_hidden = [shard.select(hidden_full) for shard in shards]
    owner_payloads: list[torch.Tensor | None] = [None] * world

    def fake_broadcast(buf: torch.Tensor, *, src_rank: int) -> None:
        src = owner_payloads[src_rank]
        assert src is not None
        if buf.dtype == torch.uint8 and src.dtype == torch.bool:
            buf.copy_(src.view(torch.uint8))
        else:
            buf.copy_(src)

    monkeypatch.setattr(communication, "tp_broadcast", fake_broadcast)
    slices = [(150 - 128, 150), (150, 230), (430 - 128, 430)]
    expected_hidden = torch.cat([hidden_full[lo:hi] for lo, hi in slices], dim=0)
    for rank, shard in enumerate(shards):
        out_parts = []
        for lo, hi in slices:
            for owner in range(lo // shard.width, (hi - 1) // shard.width + 1):
                seg_lo = max(lo, owner * shard.width)
                seg_hi = min(hi, (owner + 1) * shard.width)
                owner_payloads[owner] = (
                    local_hidden[owner].narrow(0, seg_lo - shards[owner].start, seg_hi - seg_lo).contiguous()
                )
            out_parts.append(shard.gather_slices(local_hidden[rank], [(lo, hi)]))
        torch.testing.assert_close(torch.cat(out_parts, dim=0), expected_hidden)

    for rank, shard in enumerate(shards):
        req_states = []
        req_start = 0
        for req, (ql, cl) in enumerate(zip(query_lengths, context_lengths, strict=True)):
            lo = max(shard.start, req_start)
            hi = min(shard.start + shard.valid, req_start + ql)
            local_topk = ref_topk[req][lo - req_start : hi - req_start].contiguous() if lo < hi else None
            local_cand = ref_cand[req][lo - req_start : hi - req_start].contiguous() if lo < hi else None
            req_states.append(
                Dsv41RequestAttentionState(
                    source_layer=20,
                    keys=torch.empty((cl, 2), dtype=torch.bfloat16),
                    topk=local_topk,
                    candidates=local_cand,
                )
            )
            req_start += ql
        step = DeepseekV41AttentionStep(
            caches=(),
            swa_table=torch.zeros((3, 1), dtype=torch.int32),
            compressed_tables={},
            query_lengths=query_lengths,
            context_lengths=context_lengths,
            shard=shard,
        )
        step.request_state = tuple(req_states)
        orig_bcast = Dsv41PrefillShard._broadcast_segments

        def dispatch_broadcast(
            self_shard: Dsv41PrefillShard,
            local: torch.Tensor | None,
            *,
            local_global_start: int,
            slice_start: int,
            slice_end: int,
            tail_shape: tuple[int, ...],
            dtype: torch.dtype,
            device: torch.device,
            _orig: Callable[..., torch.Tensor] = orig_bcast,
        ) -> torch.Tensor:
            req_idx = 0
            off = 0
            for idx, ql in enumerate(query_lengths):
                if off <= slice_start < off + ql:
                    req_idx = idx
                    break
                off += ql
            ref_src = ref_cand[req_idx] if dtype == torch.bool else ref_topk[req_idx]
            for owner in range(slice_start // self_shard.width, (slice_end - 1) // self_shard.width + 1):
                seg_lo = max(slice_start, owner * self_shard.width)
                seg_hi = min(slice_end, (owner + 1) * self_shard.width)
                owner_payloads[owner] = ref_src[seg_lo - off : seg_hi - off].contiguous()
            return _orig(
                self_shard,
                local,
                local_global_start=local_global_start,
                slice_start=slice_start,
                slice_end=slice_end,
                tail_shape=tail_shape,
                dtype=dtype,
                device=device,
            )

        monkeypatch.setattr(Dsv41PrefillShard, "_broadcast_segments", dispatch_broadcast)
        tail = step.prefill_tail(
            window,
            index_topk=4,
            candidate_source_layer_id=20,
            candidate_topk_blocks=1,
            candidate_block_size=128,
        )
        assert tail.shard is None
        assert tail.query_lengths == (128, 80, 128)
        assert [st.swa_floor for st in tail.request_state] == [300 - 128, 0, 500 - 128]
        torch.testing.assert_close(tail.request_state[0].topk, ref_topk[0][-128:])
        torch.testing.assert_close(tail.request_state[1].topk, ref_topk[1])
        torch.testing.assert_close(tail.request_state[2].topk, ref_topk[2][-128:])
        assert torch.equal(tail.request_state[0].candidates, ref_cand[0][-128:])
        assert tail.request_state[1].candidates is None
        assert torch.equal(tail.request_state[2].candidates, ref_cand[2][-128:])
        monkeypatch.setattr(Dsv41PrefillShard, "_broadcast_segments", orig_bcast)


def test_packed_sharded_attention_publishes_compressor_once_and_commits_all_swa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
        Dsv41LayerCache,
        Dsv41RequestAttentionState,
    )
    from xllm.python_v2.platforms.musa.models import deepseek_v41_attention as attn_mod

    layer = DeepseekV41Attention.__new__(DeepseekV41Attention)
    torch.nn.Module.__init__(layer)
    layer.layer_id = 20
    layer.source_layer = 20
    layer.compress_ratio = 1
    layer.owns_compressor = True
    layer.owns_indexer = True
    layer.cfg = SimpleNamespace(window_size=128)

    # Total 20 tokens across 2 requests (12, 8); rank 1 owns [10, 20) overlapping both.
    shard = Dsv41PrefillShard(20, 1, 2)
    segments = (torch.arange(12, dtype=torch.int64), torch.arange(8, dtype=torch.int64))
    state = DeepseekV41AttentionStep(
        caches=(),
        swa_table=torch.tensor([[0], [1]], dtype=torch.int32),
        compressed_tables={1: torch.tensor([[2], [3]], dtype=torch.int32)},
        query_lengths=(12, 8),
        context_lengths=(12, 8),
        shard=shard,
    )
    state.request_state = (Dsv41RequestAttentionState(), Dsv41RequestAttentionState())
    cache = Dsv41LayerCache(torch.zeros((2, 16, 4), dtype=torch.bfloat16))
    comp_calls = 0
    pub_slices: list[tuple[int, int]] = []
    sel_calls: list[tuple[int, bool]] = []
    swa_commits: list[tuple[int, int]] = []

    def fake_comp(hidden: torch.Tensor, shard_arg: Dsv41PrefillShard) -> torch.Tensor:
        nonlocal comp_calls
        comp_calls += 1
        return torch.zeros((20, 4), dtype=torch.bfloat16)

    def fake_pub(
        hidden: torch.Tensor,
        pos: torch.Tensor,
        rope_table: torch.Tensor,
        cache_arg: object,
        swa_pages: torch.Tensor,
        table_arg: torch.Tensor,
        local: SimpleNamespace,
        start: int,
        ctx: int,
        *,
        projected: torch.Tensor | None = None,
    ) -> None:
        assert projected is not None
        pub_slices.append((start, projected.shape[0]))
        local.source_layer = 20
        local.keys = torch.zeros((ctx, 4), dtype=torch.bfloat16)

    def fake_sel(
        hidden: torch.Tensor,
        query_input: torch.Tensor,
        pos: torch.Tensor,
        rope_table: torch.Tensor,
        local: SimpleNamespace,
        *,
        verify: bool,
        allow_tp8_shard: bool = False,
    ) -> None:
        sel_calls.append((pos.numel(), allow_tp8_shard))
        local.topk = torch.zeros((pos.numel(), 2), dtype=torch.int32)

    monkeypatch.setattr(layer, "_project_sharded_compressor", fake_comp)
    monkeypatch.setattr(layer, "_publish_compressed", fake_pub)
    monkeypatch.setattr(layer, "_select_compressed", fake_sel)
    monkeypatch.setattr(layer, "_sparse_attention", lambda q, rows, picks: q + 1)
    monkeypatch.setattr(layer, "_project_output", lambda att, pos, rt, s, **kw: att)
    monkeypatch.setattr(attn_mod.ops, "deepseek_v41_paged_ring_read", lambda c, t, s, w: torch.zeros((w, 4), dtype=torch.bfloat16))
    monkeypatch.setattr(attn_mod.ops, "deepseek_v41_swa_prefill_sparse_picks", lambda *a: torch.zeros((a[0].numel(), 64), dtype=torch.int32))
    monkeypatch.setattr(
        attn_mod.ops,
        "deepseek_v41_scatter_wide_prefill_cache_native",
        lambda c, t, s, k: swa_commits.append((int(t.item()), k.shape[0])),
    )

    out = layer._forward_packed_sharded(
        torch.zeros((10, 4), dtype=torch.bfloat16),
        torch.zeros((10, 4), dtype=torch.bfloat16),
        torch.zeros((10, 2, 4), dtype=torch.bfloat16),
        torch.zeros((20, 4), dtype=torch.bfloat16),
        segments,
        torch.arange(10, dtype=torch.int64),
        torch.empty(0),
        cache,
        state,
        shard,
        skip_qdq=False,
        skip_tp8_allreduce=False,
    )
    assert comp_calls == 1
    assert pub_slices == [(0, 12), (0, 8)]
    assert sel_calls == [(2, False), (8, False)]
    assert swa_commits == [(0, 12), (1, 8)]
    assert torch.equal(out, torch.ones((10, 2, 4), dtype=torch.bfloat16))


def test_w6c_prefill_tp8_indexer_shards_aligned_and_padded_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
        Dsv41RequestAttentionState,
    )
    from xllm.python_v2.platforms.musa.ops.distributed import communication

    world = 8
    for orig_n in (128, 70):
        hidden = torch.arange(orig_n * 4, dtype=torch.float32).reshape(orig_n, 4)
        query_input = hidden + 1.0
        positions = torch.arange(orig_n, dtype=torch.int64)
        candidates = (torch.arange(orig_n * 16).reshape(orig_n, 16) % 2 == 0)
        per_rank_chunks: list[torch.Tensor] = []

        def make_layer(rank: int) -> DeepseekV41Attention:
            layer = DeepseekV41Attention.__new__(DeepseekV41Attention)
            torch.nn.Module.__init__(layer)
            layer.cfg = SimpleNamespace(tp_size=world, tp_rank=rank, candidate_source_layer_id=20)
            layer.layer_id = 24
            layer._prefill_tp8_indexer = True
            monkeypatch.setattr(layer, "_prepare_index_query", lambda h, qi, pos, rt, comm: (h, qi, pos))
            monkeypatch.setattr(
                layer,
                "_score_and_select",
                lambda prep, pos, loc, cand_st, *, verify, query_rows=None: torch.stack(
                    (pos.to(torch.int32), cand_st.candidates.sum(dim=1).to(torch.int32)), dim=1
                ),
            )
            return layer

        for rank in range(world):
            layer = make_layer(rank)
            monkeypatch.setattr(
                communication,
                "tp_all_gather",
                lambda val, *, dim, world_size, chunks=per_rank_chunks: (
                    chunks.append(val.clone()),
                    val.repeat(world_size, 1),
                )[1],
            )
            local = Dsv41RequestAttentionState(
                source_layer=20,
                keys=torch.empty((16, 2)),
                indices=torch.empty((16, 2)),
                candidates=candidates,
            )
            layer._select_compressed(
                hidden, query_input, positions, torch.empty(0), local, verify=False, allow_tp8_shard=True
            )
        gathered = torch.cat(per_rank_chunks, dim=0)[:orig_n]
        expected = torch.stack((positions.to(torch.int32), candidates.sum(dim=1).to(torch.int32)), dim=1)
        assert torch.equal(gathered, expected)


def test_q6_graphs_follow_device_support() -> None:
    from xllm.python_v2.platforms.musa.deepseek_v41_verify_replay import Dsv41Q6Graphs

    assert Dsv41Q6Graphs(supported_device=True).enabled is True
    assert Dsv41Q6Graphs(supported_device=False).enabled is False



def test_select_captured_capacity_picks_tightest_bucket() -> None:
    from xllm.python_v2.platforms.musa.deepseek_v41_verify_replay import _select_captured_capacity

    entries = {
        (4, 24576): object(),
        (4, 28672): object(),
        (4, 32768): object(),
        (4, 41216): object(),
    }
    assert _select_captured_capacity(entries, 4, 23500, 384, 64) == 24576
    assert _select_captured_capacity(entries, 4, 25000, 410, 64) == 28672
    assert _select_captured_capacity(entries, 4, 29000, 460, 64) == 32768
    assert _select_captured_capacity(entries, 4, 33000, 520, 64) == 41216

@pytest.mark.parametrize("zerocopy", [True, False])
def test_prefill_tail_zerocopy_skips_pad_tail(zerocopy: bool) -> None:
    from xllm.python_v2.platforms.musa.models.deepseek_v41 import (
        DeepseekV41Config,
        DeepseekV41Model,
    )

    class _StubLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention = SimpleNamespace(compress_ratio=0)

        def _forward_layer(
            self,
            hidden: torch.Tensor,
            carried_pre: torch.Tensor,
            *_args: object,
            **_kwargs: object,
        ) -> tuple[torch.Tensor, torch.Tensor, None]:
            return hidden, carried_pre, None

    cfg = DeepseekV41Config.from_dict(
        {
            "vocab_size": 16,
            "hidden_size": 4,
            "n_layers": 2,
            "n_heads": 2,
            "head_dim": 2,
            "q_lora_rank": 2,
            "kv_lora_rank": 2,
            "hc_mult": 2,
            "window_size": 2,
            "layers_to_capture": [1],
        }
    )
    target = DeepseekV41Model.__new__(DeepseekV41Model)
    torch.nn.Module.__init__(target)
    target.cfg = cfg
    target.embed_tokens = torch.nn.Embedding(16, 4)
    target.layers = torch.nn.ModuleList([_StubLayer(), _StubLayer()])
    target.norm = torch.nn.Identity()
    target.engram = None
    target._partition_end = 0
    target._replay_layer = 1
    target._zerocopy_prefill_tail = zerocopy
    target._pending_verify = None
    target._pending_tree = None
    rope = torch.zeros((8, 1), dtype=torch.float32)

    step = DeepseekV41AttentionStep(
        caches=(),
        swa_table=torch.zeros((2, 1), dtype=torch.int32),
        compressed_tables={},
        query_lengths=(4, 3),
        context_lengths=(4, 3),
    )
    ctx = ForwardContext({DeepseekV41AttentionStep: step})
    input_ids = torch.arange(7, dtype=torch.int64)
    positions = torch.tensor([0, 1, 2, 3, 0, 1, 2], dtype=torch.int64)
    with torch.no_grad(), set_forward_context(ctx):
        out, aux = target(input_ids, positions, (rope, rope), None, -1)
    expected_rows = 4 if zerocopy else 7
    assert out.shape == (expected_rows, 4)
    assert aux.shape == (expected_rows, 4)
    tail_ids = torch.tensor([2, 3, 5, 6], dtype=torch.int64)
    expected_tail = target.embed_tokens(tail_ids)
    if zerocopy:
        torch.testing.assert_close(out, expected_tail)
        torch.testing.assert_close(aux, expected_tail)
    else:
        torch.testing.assert_close(out[tail_ids], expected_tail)
        torch.testing.assert_close(aux[tail_ids], expected_tail)


def test_p1p_21504_bucket_and_refresh_tables_skip_trailing_fill(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.deepseek_v41_verify_replay import _refresh_tables, _select_captured_capacity

    entries = {
        (4, 21504): object(),
        (4, 24576): object(),
        (4, 28672): object(),
        (4, 32768): object(),
    }
    del monkeypatch
    assert _select_captured_capacity(entries, 4, 21000, 330, 64) == 21504
    assert _select_captured_capacity(entries, 4, 21505, 337, 64) == 24576

    dest = DeepseekV41AttentionStep(
        caches=(),
        swa_table=torch.full((2, 6), -1, dtype=torch.int32),
        compressed_tables={1: torch.full((2, 6), -1, dtype=torch.int32)},
        query_lengths=(6, 6),
        context_lengths=(12, 12),
    )
    src_wide = DeepseekV41AttentionStep(
        caches=(),
        swa_table=torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int32),
        compressed_tables={1: torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32)},
        query_lengths=(6, 6),
        context_lengths=(12, 12),
    )
    prev = _refresh_tables(dest, src_wide, prev_cols={0: 0, 1: 0})
    assert prev == {0: 4, 1: 4}
    assert dest.swa_table[:, 4:].eq(-1).all()

    # Sentinel at col 5 must remain untouched when shrinking from 4 -> 2 (only cols [2:4] cleared).
    dest.swa_table[:, 5] = 99
    src_narrow = DeepseekV41AttentionStep(
        caches=(),
        swa_table=torch.tensor([[30, 31], [40, 41]], dtype=torch.int32),
        compressed_tables={1: torch.tensor([[9, 10], [11, 12]], dtype=torch.int32)},
        query_lengths=(6, 6),
        context_lengths=(12, 12),
    )
    prev = _refresh_tables(dest, src_narrow, prev_cols=prev)
    assert prev == {0: 2, 1: 2}
    assert dest.swa_table[:, :2].tolist() == [[30, 31], [40, 41]]
    assert dest.swa_table[:, 2:4].eq(-1).all()
    assert dest.swa_table[:, 5].eq(99).all()


def test_p1p_unified_graph_commit_cpp_dispatch_skips_positions_d2h(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.deepseek_v41_verify_replay import UnifiedGraphCommitState
    from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops

    positions = torch.tensor([10, 11, 12, 13, 11, 12, 20, 21, 22, 23, 22, 23], dtype=torch.int64)
    tree = Dsv41TreeVerify(("r0", "r1"), positions, (10, 20), (6, 6))
    # Simulate deferred GPU positions so any access to tree.requests would fail.
    tree._requests = None
    monkeypatch.setattr(
        tree,
        "_materialize_requests",
        lambda: (_ for _ in ()).throw(AssertionError("tree.requests must not be materialized")),
    )
    c1_table = torch.zeros((2, 4), dtype=torch.int32)
    c2_table = torch.zeros((2, 4), dtype=torch.int32)
    state = DeepseekV41AttentionStep(
        caches=(),
        swa_table=torch.zeros((2, 4), dtype=torch.int32),
        compressed_tables={1: c1_table, 2: c2_table},
        query_lengths=(6, 6),
        context_lengths=(16, 26),
        is_spec_verify=True,
        tree=tree,
    )
    swa_meta = torch.zeros((2, 4), dtype=torch.int64)
    c1_meta = torch.zeros((1, 11), dtype=torch.int64)
    c2_meta = torch.zeros((1, 11), dtype=torch.int64)
    park_meta = torch.zeros((1, 9), dtype=torch.int64)
    captured: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        ops,
        "deepseek_v41_w6j_unified_graph_commit",
        lambda *args: captured.append(args),
    )
    pending = UnifiedGraphCommitState(
        (),
        (),
        state,
        swa_layer_meta=swa_meta,
        c1_layer_meta=c1_meta,
        c2_layer_meta=c2_meta,
        park_layer_meta=park_meta,
        swa_head_dim=576,
        c1_stride=6,
        c2_stride=3,
        park_stride=3,
        use_cpp_unified_commit=True,
    )
    accepted = torch.tensor([[1, 2, -1, -1, -1, -1], [3, 4, 5, 6, -1, -1]], dtype=torch.int64)
    winners = torch.tensor([2, 14], dtype=torch.int64)
    pending.finish(("r0", "r1"), accepted, winners)
    assert tree.journal._finished is True
    assert len(captured) == 1
    assert captured[0][2] == (10, 20)
    assert captured[0][4] == 576
    assert captured[0][9] is c1_table
    assert captured[0][12] is c2_table


def test_p1p_engram_injection_uses_custom_ar_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from xllm.python_v2.platforms.musa.models import deepseek_v41_engram as engram
    from xllm.python_v2.platforms.musa.ops.distributed import communication

    inj = engram._EngramInjection(
        projection=torch.zeros((20, 32), dtype=torch.bfloat16),
        query_weight=torch.ones((4, 4), dtype=torch.bfloat16),
        key_weight=torch.ones((4, 4), dtype=torch.bfloat16),
    )
    inj.local_weight = torch.zeros((20, 8), dtype=torch.uint8)
    inj.local_scale = torch.ones((1, 1), dtype=torch.float32)

    class _FakeMusaTensor:
        def __init__(self, data: torch.Tensor) -> None:
            self._data = data
            self.device = SimpleNamespace(type="musa")
            self.dtype = data.dtype

        def size(self, dim: int) -> int:
            return self._data.size(dim)

    calls: list[str] = []
    raw = _FakeMusaTensor(torch.ones((1, 20), dtype=torch.bfloat16))
    reduced_out = torch.full((1, 20), 7.0, dtype=torch.bfloat16)
    monkeypatch.setattr(engram.ops, "deepseek_v41_engram_projection", lambda *_: raw, raising=False)
    monkeypatch.setattr(
        engram.ops,
        "deepseek_v41_engram_gate",
        lambda _h, kv, *_args: kv,
        raising=False,
    )
    monkeypatch.setitem(
        sys.modules,
        "xllm_runtime",
        SimpleNamespace(dsv41_allreduce_tp=lambda _t: (calls.append("custom") or reduced_out)),
    )
    monkeypatch.setattr(communication, "tp_all_reduce", lambda _t: calls.append("mccl"))
    out = inj(torch.zeros((1, 4, 4), dtype=torch.bfloat16), torch.zeros((1, 8), dtype=torch.bfloat16), torch.tensor([True]))
    assert calls == ["custom"]
    assert out is reduced_out

    for rows in (144, 256, 384):
        boundary_raw = _FakeMusaTensor(torch.ones((rows, 20), dtype=torch.bfloat16))
        monkeypatch.setattr(engram.ops, "deepseek_v41_engram_projection", lambda *_, r=boundary_raw: r, raising=False)
        calls.clear()
        boundary_out = inj(
            torch.zeros((rows, 4, 4), dtype=torch.bfloat16),
            torch.zeros((rows, 8), dtype=torch.bfloat16),
            torch.ones((rows,), dtype=torch.bool),
        )
        assert calls == ["custom"]
        assert boundary_out is reduced_out

    wide_raw = _FakeMusaTensor(torch.ones((385, 20), dtype=torch.bfloat16))
    monkeypatch.setattr(engram.ops, "deepseek_v41_engram_projection", lambda *_: wide_raw, raising=False)
    calls.clear()
    wide_out = inj(
        torch.zeros((385, 4, 4), dtype=torch.bfloat16),
        torch.zeros((385, 8), dtype=torch.bfloat16),
        torch.ones((385,), dtype=torch.bool),
    )
    assert calls == ["mccl"]
    assert wide_out is wide_raw


def test_p1q_draft_lmhead_pad16_only_below_16(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from xllm.python_v2.platforms.musa.models.speculative import deepseek_v41_dspark as dspark_mod

    model = dspark_mod.DeepseekV41DsparkForCausalLM.__new__(dspark_mod.DeepseekV41DsparkForCausalLM)
    model.cfg = SimpleNamespace(tp_rank=0, tp_size=1)
    model.lm_head = SimpleNamespace(weight=torch.zeros((8, 4), dtype=torch.bfloat16))
    model.markov_embed = SimpleNamespace(weight=torch.zeros((8, 4), dtype=torch.bfloat16))
    model._markov_head_shard = torch.zeros((8, 4), dtype=torch.bfloat16)

    seen_rows: list[int] = []
    orig_linear = dspark_mod.F.linear

    def _capture_linear(inp: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        seen_rows.append(inp.size(0))
        return orig_linear(inp, weight)

    class _StopAfterLinear(RuntimeError):
        pass

    monkeypatch.setitem(sys.modules, "xllm_runtime", SimpleNamespace())
    monkeypatch.setattr(dspark_mod.F, "linear", _capture_linear)
    monkeypatch.setattr(
        dspark_mod.ops,
        "deepseek_v41_w8o_dspark_markov_local_pack_top2",
        lambda *_args: (_ for _ in ()).throw(_StopAfterLinear()),
        raising=False,
    )
    with pytest.raises(_StopAfterLinear):
        model.propose_tree_2b_fused(torch.zeros((5, 4), dtype=torch.bfloat16), torch.zeros((1,), dtype=torch.int64))
    with pytest.raises(_StopAfterLinear):
        model.propose_tree_2b_fused(torch.zeros((20, 4), dtype=torch.bfloat16), torch.zeros((4,), dtype=torch.int64))
    assert seen_rows == [16, 20]


def test_p1s_replay_copies_before_engram_refresh_and_ring_table_inplace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xllm.python_v2.platforms.musa import deepseek_v41_verify_replay as replay_mod
    from xllm.python_v2.platforms.musa.models.speculative import deepseek_v41_dspark as dspark_mod

    # 1) Verify _copy_graph_ring_table uses torch.index_select(..., out=target)
    dspark = dspark_mod.DeepseekV41DsparkForCausalLM.__new__(dspark_mod.DeepseekV41DsparkForCausalLM)
    dspark._ring_cols_cache = {}
    src = torch.arange(12, dtype=torch.int64).view(2, 6)
    dst = torch.full((2, 10), -1, dtype=torch.int64)
    orig_ptr = dst.data_ptr()
    dspark._copy_graph_ring_table(dst, src)
    assert dst.data_ptr() == orig_ptr
    assert torch.equal(dst[0], torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3]))
    assert torch.equal(dst[1], torch.tensor([6, 7, 8, 9, 10, 11, 6, 7, 8, 9]))
    src_i32 = torch.arange(12, dtype=torch.int32).view(2, 6)
    dst_i64 = torch.full((2, 10), -1, dtype=torch.int64)
    orig_index_select = torch.index_select
    seen_out_dtypes: list[torch.dtype | None] = []

    def _checked_index_select(
        inp: torch.Tensor, dim: int, index: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        seen_out_dtypes.append(None if out is None else out.dtype)
        return orig_index_select(inp, dim, index, out=out) if out is not None else orig_index_select(inp, dim, index)

    monkeypatch.setattr(torch, "index_select", _checked_index_select)
    dspark._copy_graph_ring_table(dst_i64, src_i32)
    assert seen_out_dtypes == []
    assert torch.equal(dst_i64, dst)
    dspark._copy_graph_ring_table(dst, src)
    assert seen_out_dtypes == [torch.int64]


def test_p1u_replay_prepare_and_fused_commit_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa import deepseek_v41_verify_replay as replay_mod
    from xllm.python_v2.platforms.musa.models.deepseek_v41_engram import StagedEngramHistory
    from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops

    events: list[str] = []
    prepare_calls: list[tuple[object, ...]] = []
    commit_calls: list[tuple[object, ...]] = []

    class _TrackReplayEngram:
        def replay_prepare(
            self,
            model: object,
            tokens: torch.Tensor,
            dst_tokens: torch.Tensor,
            positions: torch.Tensor,
            dst_positions: torch.Tensor,
            destination: object,
            source: object,
            prev_cols: dict[int, int] | None,
            *,
            stage_in_journal: bool,
            fuse_branch_a_history: bool,
        ) -> tuple[StagedEngramHistory, dict[int, int], bool]:
            events.append("replay_prepare")
            prepare_calls.append((prev_cols, stage_in_journal, fuse_branch_a_history))
            history = torch.zeros((16,), dtype=torch.int32)
            slots = torch.arange(6, dtype=torch.int64)
            mapped = torch.arange(6, dtype=torch.int32)
            return StagedEngramHistory(history, slots, mapped), {0: 4}, True

    class _FakeGraph:
        def replay(self) -> None:
            events.append("replay")

    caches = (SimpleNamespace(swa=torch.zeros((1, 64, 1))),)
    captured_step = SimpleNamespace(caches=caches)
    swa_meta = torch.zeros((2, 4), dtype=torch.int64)
    entry = SimpleNamespace(
        captured_step=captured_step,
        engram=_TrackReplayEngram(),
        tokens=torch.zeros((6,), dtype=torch.int64),
        positions=torch.zeros((6,), dtype=torch.int64),
        last_table_cols={0: 2},
        graph=_FakeGraph(),
        replays=5,
        output=torch.zeros((6, 4)),
        staged_swa=(),
        staged_compressed=(),
        swa_layer_meta=swa_meta,
        c1_layer_meta=None,
        c2_layer_meta=None,
        park_layer_meta=None,
        swa_head_dim=576,
        c1_stride=6,
        c2_stride=3,
        park_stride=3,
        use_cpp_unified_commit=True,
        swa_branch_a_fused=True,
        compressed_branch_a_fused=True,
    )
    graphs = SimpleNamespace(
        enabled=True,
        batched_commit=True,
        graph_greedy_head=False,
        entries={(1, 24576): entry},
    )
    positions = torch.tensor([16384, 16385, 16386, 16387, 16385, 16386], dtype=torch.int64)
    tree = Dsv41TreeVerify(("r0",), positions, (16384,), (6,))
    state = DeepseekV41AttentionStep(
        caches=caches,
        swa_table=torch.zeros((1, 257), dtype=torch.int64),
        compressed_tables={},
        query_lengths=(6,),
        context_lengths=(16390,),
        is_spec_verify=True,
        tree=tree,
    )
    model = SimpleNamespace(
        cfg=SimpleNamespace(tp_rank=1, tp_size=8, ep_size=8),
        q6_graphs=graphs,
        model=SimpleNamespace(engram=object(), _pending_unified_commit=None, _pending_tree=None, _pending_verify=None),
    )
    monkeypatch.setattr(
        replay_mod,
        "get_forward_context",
        lambda: SimpleNamespace(layer_synchronizer=None, layer_load_context=None),
    )
    monkeypatch.setattr(replay_mod.torch, "musa", SimpleNamespace(current_stream=lambda: None), raising=False)
    monkeypatch.setattr(ops, "deepseek_v41_w6j_unified_graph_commit", lambda *args: commit_calls.append(args))
    out = replay_mod.try_live_graph(model, torch.zeros((6,), dtype=torch.int64), positions, None, state)
    assert out is entry.output
    assert events == ["replay_prepare", "replay"]
    assert prepare_calls == [({0: 2}, False, True)]
    assert entry.last_table_cols == {0: 4}
    pending = model.model._pending_unified_commit
    assert pending is not None
    pending.finish(("r0",), torch.tensor([[1, 2, -1, -1, -1, -1]], dtype=torch.int64), torch.tensor([2], dtype=torch.int64))
    assert len(commit_calls) == 1
    assert commit_calls[0][-3:] == (True, True, True)


def test_local_compressor_publish_ratio1_and_ratio2_odd_count(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.ops.distributed import communication

    # Ratio 1 with non-multiple-of-8 count slices exact rows after gathering compact outputs.
    shard_r1 = Dsv41PrefillShard(count=29, rank=7, world=8)
    assert (shard_r1.width, shard_r1.start, shard_r1.valid) == (4, 28, 1)
    full_hidden_r1 = torch.arange(29, dtype=torch.bfloat16).unsqueeze(1).expand(29, 4).contiguous()
    local_hidden_r1 = shard_r1.select(full_hidden_r1)
    committed_r1: list[tuple[torch.Tensor, torch.Tensor, int]] = []

    def fake_rope_quant(x: torch.Tensor, starts: torch.Tensor, rope: torch.Tensor, g: int, e4m3: bool) -> torch.Tensor:
        return (x + starts.unsqueeze(1).to(x.dtype)) if e4m3 else (x + 100)

    def fake_all_gather_r1(val: torch.Tensor, *, dim: int, world_size: int) -> torch.Tensor:
        assert dim == 0 and world_size == 8 and val.shape[0] == 4
        return torch.cat([val.new_full((4, val.shape[1]), r) for r in range(7)] + [val], dim=0)

    monkeypatch.setattr(ops, "deepseek_v41_rope_fp4_quant", fake_rope_quant)
    monkeypatch.setattr(communication, "tp_all_gather", fake_all_gather_r1)
    monkeypatch.setattr(
        ops,
        "deepseek_v41_paged_scatter_commit",
        lambda cache, tbl, vals, starts, ratio: committed_r1.append((vals.clone(), starts.clone(), ratio)),
    )
    monkeypatch.setattr(ops, "deepseek_v41_paged_gather", lambda *a: torch.zeros((29, 4), dtype=torch.bfloat16))
    layer_r1 = SimpleNamespace(
        layer_id=20,
        compress_ratio=1,
        _local_compressor_publish=True,
        compressor_kv=torch.nn.Identity(),
        compressor_norm=torch.nn.Identity(),
        index_wk=torch.nn.Identity(),
        index_k_norm=torch.nn.Identity(),
    )
    cache_r1 = SimpleNamespace(key=torch.zeros((2, 32, 4)), index=torch.zeros((2, 32, 4)))
    DeepseekV41Attention._publish_compressed(
        layer_r1,
        local_hidden_r1,
        torch.arange(10, 39, dtype=torch.int64),
        torch.empty(0),
        cache_r1,
        torch.tensor([[0, 1]]),
        torch.tensor([[0, 1]]),
        SimpleNamespace(),
        10,
        39,
        shard_r1,
    )
    assert len(committed_r1) == 2
    assert committed_r1[0][0].shape == (29, 4) and committed_r1[0][1].tolist() == list(range(10, 39))
    # Rank 7's valid row (index 28) carries hidden=28 + position=38 = 66.
    assert committed_r1[0][0][28, 0].item() == 66.0

    # Ratio 2 with even width=4 and odd count=31 broadcasts and parks final unmatched even token on non-owner ranks.
    shard_r2 = Dsv41PrefillShard(count=31, rank=0, world=8)
    assert (shard_r2.width, shard_r2.start, shard_r2.valid) == (4, 0, 4)
    pool_calls: list[tuple[int, int]] = []
    bcast_calls: list[int] = []
    committed_r2: list[tuple[torch.Tensor, torch.Tensor, int]] = []

    def fake_pair_pool(v: torch.Tensor, s: torch.Tensor, swa, ck, cs, start: int, bs: int):
        pool_calls.append((start, v.shape[0]))
        groups = (start + v.shape[0]) // 2 - start // 2
        return torch.zeros((groups, v.shape[1]), dtype=torch.bfloat16), torch.arange(groups, dtype=torch.int64) * 2 + start

    monkeypatch.setattr(ops, "deepseek_v41_pair_pool", fake_pair_pool)
    monkeypatch.setattr(
        communication,
        "tp_all_gather",
        lambda val, *, dim, world_size: val.repeat(world_size, 1),
    )
    monkeypatch.setattr(communication, "tp_broadcast", lambda tensor, *, src_rank: bcast_calls.append(src_rank))
    monkeypatch.setattr(
        ops,
        "deepseek_v41_paged_scatter_commit",
        lambda cache, tbl, vals, starts, ratio: committed_r2.append((vals.clone(), starts.clone(), ratio)),
    )
    monkeypatch.setattr(ops, "deepseek_v41_paged_gather", lambda *a: torch.zeros((15, 4), dtype=torch.bfloat16))
    layer_r2 = SimpleNamespace(
        layer_id=2,
        compress_ratio=2,
        _local_compressor_publish=True,
        compressor_kv_gate_bf16=None,
        compressor_kv=torch.nn.Identity(),
        compressor_gate=torch.nn.Identity(),
        compressor_norm=torch.nn.Identity(),
        index_wk=torch.nn.Identity(),
        index_k_norm=torch.nn.Identity(),
    )
    cache_r2 = SimpleNamespace(
        swa=torch.zeros((2, 32, 4)),
        key=torch.zeros((2, 32, 4)),
        index=torch.zeros((2, 32, 4)),
        compressor_kv=torch.zeros((2, 32, 4)),
        compressor_score=torch.zeros((2, 32, 4)),
    )
    DeepseekV41Attention._publish_compressed(
        layer_r2,
        torch.zeros((4, 4), dtype=torch.bfloat16),
        torch.arange(100, 131, dtype=torch.int64),
        torch.empty(0),
        cache_r2,
        torch.tensor([[0, 1, 2, 3, 4]]),
        torch.tensor([[0, 1, 2]]),
        SimpleNamespace(),
        100,
        131,
        shard_r2,
    )
    assert pool_calls == [(100, 4), (130, 1)]
    assert bcast_calls == [7]
    assert committed_r2[0][0].shape == (15, 4) and committed_r2[0][1].tolist() == list(range(100, 130, 2))


def test_skip_dummy_ring_cat_uses_window_offset_when_cold(monkeypatch: pytest.MonkeyPatch) -> None:
    ring_called = False
    seen_picks: list[tuple[int, int, int]] = []

    def fake_ring(*args):
        nonlocal ring_called
        ring_called = True
        return torch.zeros((128, 4), dtype=torch.bfloat16)

    def fake_picks(pos, topk, prev, floor, window, base_rows, comp_rows):
        seen_picks.append((prev, floor, base_rows))
        return torch.zeros((pos.numel(), 64), dtype=torch.int32)

    monkeypatch.setattr(ops, "deepseek_v41_paged_ring_read", fake_ring)
    monkeypatch.setattr(ops, "deepseek_v41_swa_prefill_sparse_picks", fake_picks)
    monkeypatch.setattr(ops, "deepseek_v41_scatter_wide_prefill_cache_native", lambda *a: None)
    target = SimpleNamespace(
        layer_id=0, compress_ratio=0, cfg=SimpleNamespace(window_size=128), _skip_dummy_ring_cat=True
    )
    target._sparse_attention = lambda q, rows, picks: q
    keys = torch.zeros((160, 4), dtype=torch.bfloat16)
    step = DeepseekV41AttentionStep((), torch.tensor([[0]]), {}, (160,), (160,))
    DeepseekV41Attention._attend_request(
        target, keys, keys, keys, keys, torch.arange(160, dtype=torch.int64), torch.empty(0),
        SimpleNamespace(swa=keys), step, 0,
    )
    assert not ring_called
    assert seen_picks == [(128, 0, 160)]


def test_prefill_reuse_packed_kv_and_picks_across_reuse_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.models.deepseek_v41_attention import _clear_prefill_cache

    pick_calls = 0
    seen_rows: list[torch.Tensor] = []
    past_by_layer = {
        21: torch.full((4, 8), 1.0, dtype=torch.bfloat16),
        22: torch.full((4, 8), 2.0, dtype=torch.bfloat16),
    }
    current_layer = 21

    def fake_ring(*args: object) -> torch.Tensor:
        return past_by_layer[current_layer]

    def fake_picks(*args: object) -> torch.Tensor:
        nonlocal pick_calls
        pick_calls += 1
        return torch.full((8, 64), pick_calls, dtype=torch.int32)

    monkeypatch.setattr(ops, "deepseek_v41_paged_ring_read", fake_ring)
    monkeypatch.setattr(ops, "deepseek_v41_swa_prefill_sparse_picks", fake_picks)
    monkeypatch.setattr(ops, "deepseek_v41_scatter_wide_prefill_cache_native", lambda *a: None)

    step = DeepseekV41AttentionStep((), torch.tensor([[0]]), {1: torch.tensor([[0]])}, (8,), (20,))
    local = step.request_state[0]
    local.source_layer = 20
    local.keys = torch.arange(12 * 8, dtype=torch.bfloat16).reshape(12, 8)
    local.topk = torch.zeros((8, 4), dtype=torch.int32)
    positions = torch.arange(12, 20, dtype=torch.int64)

    def run_layer(layer_id: int, key_val: float) -> None:
        nonlocal current_layer
        current_layer = layer_id
        target = SimpleNamespace(
            layer_id=layer_id,
            source_layer=20,
            _last_source_layer=20,
            compress_ratio=1,
            owns_compressor=False,
            owns_indexer=False,
            cfg=SimpleNamespace(window_size=128),
            _skip_dummy_ring_cat=True,
        )
        target._sparse_attention = lambda q, rows, picks: (seen_rows.append(rows.clone()), q)[1]
        key = torch.full((8, 8), key_val, dtype=torch.bfloat16)
        DeepseekV41Attention._attend_request(
            target, key, key, key, key, positions, torch.empty(0), SimpleNamespace(swa=key), step, 0
        )

    run_layer(21, 10.0)
    first_buf = local.packed_rows
    assert first_buf is not None and pick_calls == 1
    run_layer(22, 20.0)
    assert local.packed_rows is first_buf
    assert pick_calls == 1
    assert torch.equal(seen_rows[0], torch.cat((past_by_layer[21], torch.full((8, 8), 10.0, dtype=torch.bfloat16), local.keys), dim=0))
    assert torch.equal(seen_rows[1], torch.cat((past_by_layer[22], torch.full((8, 8), 20.0, dtype=torch.bfloat16), local.keys), dim=0))

    _clear_prefill_cache(local, clear_rows=False, clear_picks=True)
    run_layer(22, 20.0)
    assert pick_calls == 2


def test_local_compressor_publish_packs_single_allgather(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.models.deepseek_v41_attention import _gather_packed_compressed
    from xllm.python_v2.platforms.musa.ops.distributed import communication

    ag_shapes: list[tuple[int, ...]] = []

    def fake_ag(val: torch.Tensor, *, dim: int, world_size: int) -> torch.Tensor:
        ag_shapes.append(tuple(val.shape))
        return torch.cat([val + rank for rank in range(world_size)], dim=dim)

    monkeypatch.setattr(communication, "tp_all_gather", fake_ag)
    keys = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6)
    indices = torch.arange(8, dtype=torch.bfloat16).reshape(4, 2) + 100
    all_keys, all_indices, packed = _gather_packed_compressed(
        keys, indices, world=8, count=29, device=torch.device("cpu")
    )
    assert packed is True
    assert ag_shapes == [(4, 8)]
    assert all_keys.shape == (29, 6) and all_indices.shape == (29, 2)
    assert torch.equal(all_keys[:4], keys) and torch.equal(all_indices[:4], indices)
    assert torch.equal(all_keys[4:8], keys + 1) and torch.equal(all_indices[4:8], indices + 1)


def test_active_unified_capacities_include_fine_c4_buckets(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.deepseek_v41_verify_replay import (
        Dsv41Q6Graphs,
        _active_unified_capacities,
        _startup_precapture_capacities,
    )

    monkeypatch.delenv("XLLM_DSV41_PRECAPTURE_DP1_CAPS", raising=False)
    default_caps = _active_unified_capacities()
    assert default_caps == (512, 3072, 4096, 12288, 16384, 21504, 24576, 28672, 32768, 41216, 65536, 114688, 163840)
    assert all(cap % 256 == 0 for cap in default_caps)
    assert _startup_precapture_capacities(batch=1)[-2:] == (65536, 114688)
    assert _startup_precapture_capacities(batch=4)[-1] == 65536
    assert _startup_precapture_capacities(batch=16)[-1] == 65536
    assert _startup_precapture_capacities(batch=17)[-1] == 41216
    assert Dsv41Q6Graphs(supported_device=True).max_entries == 256


def test_decode_fp8_env_parsing_boundaries_and_q6_max_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.deepseek_v41_verify_replay import Dsv41Q6Graphs
    from xllm.python_v2.platforms.musa.models.deepseek_v41_config import (
        default_sqmma_max_m,
        parse_bool_env,
        parse_positive_int_env,
    )

    monkeypatch.setenv("XLLM_DSV41_TEST_BOOL", "true")
    assert parse_bool_env("XLLM_DSV41_TEST_BOOL", False) is True
    monkeypatch.setenv("XLLM_DSV41_TEST_BOOL", "off")
    assert parse_bool_env("XLLM_DSV41_TEST_BOOL", True) is False
    monkeypatch.setenv("XLLM_DSV41_TEST_BOOL", "invalid")
    assert parse_bool_env("XLLM_DSV41_TEST_BOOL", True) is True

    monkeypatch.setenv("XLLM_DSV41_TEST_INT", "")
    assert parse_positive_int_env("XLLM_DSV41_TEST_INT", 61) == 61
    monkeypatch.setenv("XLLM_DSV41_TEST_INT", "abc")
    assert parse_positive_int_env("XLLM_DSV41_TEST_INT", 61) == 61
    monkeypatch.setenv("XLLM_DSV41_TEST_INT", "0")
    assert parse_positive_int_env("XLLM_DSV41_TEST_INT", 61) == 61
    monkeypatch.setenv("XLLM_DSV41_TEST_INT", "-5")
    assert parse_positive_int_env("XLLM_DSV41_TEST_INT", 61) == 61
    monkeypatch.setenv("XLLM_DSV41_TEST_INT", "72")
    assert parse_positive_int_env("XLLM_DSV41_TEST_INT", 61) == 72

    assert default_sqmma_max_m(torch.device("cpu")) == 48

    monkeypatch.setenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS", ",".join(str(i) for i in range(1, 33)))
    monkeypatch.delenv("XLLM_DSV41_PRECAPTURE_DP1_CAPS", raising=False)
    assert Dsv41Q6Graphs(supported_device=True).max_entries >= 337
    # R2-F4: align bucket parsing with profile_manager.cpp (space/tab + break on invalid token).
    monkeypatch.setenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS", " ".join(str(i) for i in range(1, 33)))
    assert Dsv41Q6Graphs(supported_device=True).max_entries >= 337
    monkeypatch.setenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS", "1\t16\t32")
    assert Dsv41Q6Graphs(supported_device=True).max_entries == 384
    monkeypatch.setenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS", "1,foo,32")
    assert Dsv41Q6Graphs(supported_device=True).max_entries == 256
    monkeypatch.setenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS", "1, 12abc, 32")
    assert Dsv41Q6Graphs(supported_device=True).max_entries == 256
    monkeypatch.delenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS", raising=False)
    assert Dsv41Q6Graphs(supported_device=True).max_entries == 256


def test_decode_fp8_lm_head_and_attention_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.models import deepseek_v41_attention as attn_mod
    from xllm.python_v2.platforms.musa.models.deepseek_v41 import DeepseekV41ForCausalLM
    from xllm.python_v2.platforms.musa.models.deepseek_v41_attention import DeepseekV41Attention
    from xllm.python_v2.platforms.musa.models.deepseek_v41_config import DeepseekV41Config

    # F7/R2-F3: verify real project_local_lm_head(allow_fp8=False) uses F.linear
    # even when rows >= min_m and FP8 ops exist.
    model = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    model.cfg = SimpleNamespace(tp_size=1)
    model._decode_fp8_lm_head = True
    model._lm_head_fp8_t = torch.zeros((16, 16), dtype=torch.float8_e4m3fn)
    model._lm_head_col_scale = torch.ones((1, 16), dtype=torch.float32)
    model._decode_fp8_lm_head_min_m = 61
    model.lm_head = SimpleNamespace(weight=torch.zeros((16, 16), dtype=torch.bfloat16))
    fp8_calls = 0
    linear_calls = 0

    def fail_fp8(_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal fp8_calls
        fp8_calls += 1
        raise AssertionError("FP8 quant must not run when allow_fp8=False or rows=0")

    def spy_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        nonlocal linear_calls
        linear_calls += 1
        return torch.zeros((x.shape[0], w.shape[0]), dtype=torch.bfloat16)

    fake_musa_hidden = SimpleNamespace(
        size=lambda d: 64 if d == 0 else 16,
        shape=(64, 16),
        device=SimpleNamespace(type="musa"),
        dtype=torch.bfloat16,
    )
    monkeypatch.setattr(torch.nn.functional, "linear", spy_linear)
    monkeypatch.setattr(
        torch.ops.xllm_ops,
        "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16",
        fail_fp8,
        raising=False,
    )
    out = DeepseekV41ForCausalLM.project_local_lm_head(model, fake_musa_hidden, allow_fp8=False)  # type: ignore[arg-type]
    assert out.shape == (64, 16)
    assert linear_calls == 1 and fp8_calls == 0

    # F8: rows=0 must bypass FP8 even when allow_fp8=True and min_m=1.
    model._decode_fp8_lm_head_min_m = 1
    out_zero = DeepseekV41ForCausalLM.project_local_lm_head(model, torch.zeros((0, 16), dtype=torch.bfloat16))
    assert out_zero.shape == (0, 16)
    assert fp8_calls == 0

    # compute_logits defaults to allow_fp8=False -> hits F.linear, never FP8.
    linear_calls = 0
    logits_out = model.compute_logits(fake_musa_hidden, None)  # type: ignore[arg-type]
    assert logits_out.shape == (64, 16)
    assert linear_calls == 1 and fp8_calls == 0

    # R3-F1: positive control verifying allow_fp8=True hits FP8 quant + _scaled_mm.
    model._decode_fp8_lm_head_min_m = 61
    model._decode_fp8_lm_head_logged = False
    scaled_mm_calls = 0

    def spy_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal fp8_calls
        fp8_calls += 1
        assert x is fake_musa_hidden
        return (
            torch.zeros((64, 16), dtype=torch.float8_e4m3fn),
            torch.ones((64, 1), dtype=torch.float32),
        )

    def spy_scaled_mm(
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        nonlocal scaled_mm_calls
        scaled_mm_calls += 1
        assert a.dtype == torch.float8_e4m3fn and b is model._lm_head_fp8_t
        assert scale_a.shape == (64, 1) and scale_b is model._lm_head_col_scale
        assert out_dtype == torch.bfloat16
        return torch.zeros((64, 16), dtype=torch.bfloat16)

    monkeypatch.setattr(
        torch.ops.xllm_ops,
        "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16",
        spy_fp8,
        raising=False,
    )
    monkeypatch.setattr(torch, "_scaled_mm", spy_scaled_mm)
    linear_calls = 0
    fp8_out = DeepseekV41ForCausalLM.project_local_lm_head(model, fake_musa_hidden, allow_fp8=True)  # type: ignore[arg-type]
    assert fp8_out.shape == (64, 16)
    assert fp8_calls == 1 and scaled_mm_calls == 1 and linear_calls == 0

    fp8_calls = 0
    scaled_mm_calls = 0
    logits_fp8_out = model.compute_logits(fake_musa_hidden, None, allow_fp8=True)  # type: ignore[arg-type]
    assert logits_fp8_out.shape == (64, 16)
    assert fp8_calls == 1 and scaled_mm_calls == 1 and linear_calls == 0

    # F10/R2-F3: test DeepseekV41Attention guards on a fake MUSA device so
    # device.type == "musa" does NOT short-circuit.
    orig_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **k: orig_empty(*a, **{**k, "device": "cpu"}))
    monkeypatch.setattr(attn_mod, "RowParallelLinear", lambda *a, **k: torch.nn.Module())
    monkeypatch.setattr(attn_mod, "RMSNorm", lambda *a, **k: torch.nn.Module())
    monkeypatch.setattr(torch.nn, "Linear", lambda *a, **k: torch.nn.Module())
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda _d: SimpleNamespace(multi_processor_count=60),
        ),
        raising=False,
    )
    fake_dev = SimpleNamespace(type="musa")
    base_kwargs = {
        "hidden_size": 5120,
        "n_layers": 1,
        "n_heads": 64,
        "head_dim": 512,
        "vocab_size": 129280,
        "o_groups": 8,
        "q_lora_rank": 1536,
        "o_lora_rank": 512,
        "tp_size": 8,
    }
    monkeypatch.setenv("XLLM_DSV41_DECODE_FP8_DENSE", "1")
    attn_on = DeepseekV41Attention(
        DeepseekV41Config(**base_kwargs, dsv41_replicated_attention=True),
        layer_id=0,
        dtype=torch.bfloat16,
        device=fake_dev,  # type: ignore[arg-type]
        library_path="fake.so",
    )
    assert attn_on._decode_fp8_dense is True

    monkeypatch.setenv("XLLM_DSV41_DECODE_FP8_DENSE", "0")
    attn_off = DeepseekV41Attention(
        DeepseekV41Config(**base_kwargs, dsv41_replicated_attention=True),
        layer_id=0,
        dtype=torch.bfloat16,
        device=fake_dev,  # type: ignore[arg-type]
        library_path="fake.so",
    )
    assert attn_off._decode_fp8_dense is False

    warnings: list[str] = []
    attn_mod._LOGGED_ATTN_MARKERS.discard("DECODE_FP8_DENSE_SKIP")
    monkeypatch.setattr(attn_mod.logger, "warning", lambda msg: warnings.append(str(msg)))
    monkeypatch.setenv("XLLM_DSV41_DECODE_FP8_DENSE", "1")
    attn_nonrep = DeepseekV41Attention(
        DeepseekV41Config(**base_kwargs, dsv41_replicated_attention=False),
        layer_id=0,
        dtype=torch.bfloat16,
        device=fake_dev,  # type: ignore[arg-type]
        library_path="fake.so",
    )
    assert attn_nonrep._decode_fp8_dense is False
    assert any("XLLM_DSV41_DECODE_FP8_DENSE" in w for w in warnings)


def test_dsv41_rows_129_to_144_cap256_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.models import deepseek_v41_attention as attn_mod
    from xllm.python_v2.platforms.musa.models import deepseek_v41_config as cfg_mod
    from xllm.python_v2.platforms.musa.models import deepseek_v41_moe as moe_mod
    from xllm.python_v2.platforms.musa.models.deepseek_v41_attention import DeepseekV41Attention
    from xllm.python_v2.platforms.musa.models.deepseek_v41_moe import DeepseekV41MoE
    from xllm.python_v2.platforms.musa.models.speculative import deepseek_v41_dspark as dspark_mod

    assert attn_mod._DECODE_MAX_ROWS == 384
    assert dspark_mod._WCTX_LOCAL_CAP_LIMIT == 384
    assert dspark_mod._wctx_bucket_rows(132, 384) == 160
    assert dspark_mod._wctx_bucket_rows(144, 384) == 160
    assert dspark_mod._wctx_bucket_rows(192, 384) == 192
    assert dspark_mod._wctx_bucket_rows(256, 384) == 256
    assert dspark_mod._wctx_bucket_rows(384, 384) == 384

    attn = DeepseekV41Attention.__new__(DeepseekV41Attention)
    attn._skip_verify_qdq = True
    attn._q_proj_fp8_t = None
    attn.n_heads = 64
    attn.n_groups = 8
    attn._verify_output_weight = torch.zeros(1, 1)
    attn._verify_library = "fake.so"
    step = SimpleNamespace(is_spec_verify=True)
    for rows in (128, 132, 144, 192, 256, 384):
        assert attn._use_tp8_projection(step, rows) is True
    assert attn._use_tp8_projection(step, 385) is False

    # F7: verify=False (no FP8 q_proj) exercises _skip_verify_qdq's <=384 gate;
    # verify=True unconditionally sets skip_q=True and would be vacuous.
    qdq_calls: list[int] = []

    def fake_qdq(value: torch.Tensor) -> tuple[torch.Tensor, None]:
        qdq_calls.append(value.size(0))
        return value.clone(), None

    monkeypatch.setattr(attn_mod.ops, "deepseek_v41_block32_qdq", fake_qdq)
    monkeypatch.setattr(attn, "_project_query", lambda x, verify: x)
    for rows in (144, 256, 384):
        qdq_calls.clear()
        q_in = torch.zeros(rows, 8, dtype=torch.bfloat16)
        _, idx_in = attn._prepare_queries(q_in, verify=False)
        assert idx_in is q_in
        assert qdq_calls == [rows]
    qdq_calls.clear()
    q_over = torch.zeros(385, 8, dtype=torch.bfloat16)
    _, idx_over = attn._prepare_queries(q_over, verify=False)
    assert idx_over is not q_over
    assert qdq_calls == [385]

    # F8: construct DeepseekV41MoE via __init__ (not __new__) to cover :218/:223.
    monkeypatch.delenv("XLLM_MUSA_CUSTOM_AR_MAX_BYTES", raising=False)
    tiny_cfg = cfg_mod.DeepseekV41Config.from_dict({
        "hidden_size": 5120,
        "n_layers": 1,
        "n_heads": 64,
        "head_dim": 512,
        "vocab_size": 128,
        "n_routed_experts": 384,
        "n_activated_experts": 6,
        "moe_intermediate_size": 128,
        "tp_size": 8,
        "tp_rank": 0,
        "ep_size": 8,
        "ep_rank": 0,
    })
    moe = DeepseekV41MoE(tiny_cfg, layer_id=0, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert moe._w9z_decode_max_m == 256
    assert moe._fused_w4a8_ar_max_m == cfg_mod.MAX_FUSED_MHC_ROWS
    assert moe.experts_per_rank == 48

    calls: list[str] = []

    def fake_wmma(*_args: object, **_kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append("wmma")
        return torch.zeros(1), torch.zeros(1, dtype=torch.int64)

    def fake_gate(*_args: object, **_kwargs: object) -> torch.Tensor:
        calls.append("fallback")
        return torch.zeros(1)

    def fake_topk(*_args: object, **_kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append("topk")
        return torch.zeros(1), torch.zeros(1, dtype=torch.int64)

    monkeypatch.setattr(moe_mod.ops, "deepseek_v41_gate_topk6_wmma", fake_wmma)
    monkeypatch.setattr(moe_mod.ops, "deepseek_v4_gate_bf16_fp32", fake_gate)
    monkeypatch.setattr(moe_mod.ops, "deepseek_v41_gate_topk", fake_topk)
    for rows in (144, 256):
        calls.clear()
        moe._route(torch.zeros(rows, 5120, dtype=torch.bfloat16), torch.zeros(rows, dtype=torch.int64), 1)
        assert calls == ["wmma"]
    calls.clear()
    moe._route(torch.zeros(257, 5120, dtype=torch.bfloat16), torch.zeros(257, dtype=torch.int64), 1)
    assert calls == ["fallback", "topk"]

    # F8: verify _forward_decode_raw hits w9z ragged for both G=48 and G=16 at
    # 144/256 and falls back to _forward_padded_raw at 257.
    class _FakeMusaHidden:
        def __init__(self, rows: int, width: int = 16) -> None:
            self.shape = (rows, width)
            self.dtype = torch.bfloat16
            self.device = SimpleNamespace(type="musa")

        def contiguous(self) -> _FakeMusaHidden:
            return self

    raw_calls: list[str] = []
    monkeypatch.setattr(
        moe_mod.torch.ops,
        "xllm_ops",
        SimpleNamespace(deepseek_v41_w4a8_forward_raw_ragged_decode=object()),
        raising=False,
    )
    monkeypatch.setattr(
        moe_mod.ops,
        "deepseek_v41_w4a8_forward_raw_ragged_decode",
        lambda *_a: (raw_calls.append("ragged") or (torch.zeros(1), torch.zeros(1), torch.zeros(1), 0)),
        raising=False,
    )
    monkeypatch.setattr(
        moe,
        "_forward_padded_raw",
        lambda *_a: (raw_calls.append("padded") or (torch.zeros(1), torch.zeros(1))),
    )
    moe._w9z_decode_ragged = True
    moe._w9p_blk8 = True
    moe._gate_up_input_scale = 0.25
    moe._down_input_scale = 0.5
    fake_eids = _FakeMusaHidden(1)
    for experts_per_rank in (48, 16):
        moe.experts_per_rank = experts_per_rank
        for rows in (144, 256):
            raw_calls.clear()
            moe._forward_decode_raw(_FakeMusaHidden(rows), fake_eids)
            assert raw_calls == ["ragged"]
        raw_calls.clear()
        moe._forward_decode_raw(_FakeMusaHidden(257), fake_eids)
        assert raw_calls == ["padded"]


def test_dsv41_fused_mhc_slot_limit_prevents_double_moe(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa import deepseek_v41_verify_replay as replay_mod
    from xllm.python_v2.platforms.musa.models import deepseek_v41_moe as moe_mod

    queried_hidden: list[int] = []
    assert replay_mod.fused_w4a8_combine_ar_mhc_max_rows(0) == 0

    moe = moe_mod.DeepseekV41MoE.__new__(moe_mod.DeepseekV41MoE)
    torch.nn.Module.__init__(moe)
    moe._fused_w4a8_ar_mhc = True
    moe._fused_w4a8_ar_max_m = 256
    moe._shared_max_rows = 256
    moe._shared_overlap = False
    moe._shared_w13_local = torch.zeros(4, 16, dtype=torch.bfloat16)
    moe._shared_w2_local = torch.zeros(16, 2, dtype=torch.bfloat16)
    moe._gate_up_input_scale = 0.25
    moe._down_input_scale = 0.5
    moe_calls: list[str] = []
    monkeypatch.setattr(moe, "_run_shared_tp8", lambda h: (moe_calls.append("shared") or h))
    monkeypatch.setattr(
        moe,
        "_route",
        lambda h, *_a: (moe_calls.append("route") or (torch.ones(h.size(0), 2), torch.zeros(h.size(0), 2, dtype=torch.int64))),
    )
    monkeypatch.setattr(
        moe,
        "_forward_decode_raw",
        lambda *_a: (moe_calls.append("raw") or (torch.zeros(1), torch.zeros(1), torch.zeros(1), 0)),
    )
    monkeypatch.setattr(
        moe_mod,
        "fused_w4a8_combine_ar_mhc",
        lambda *_a: (moe_calls.append("fuse") or (torch.zeros(1), None)),
    )

    def _call(rows: int) -> object:
        return moe.forward_fused_mhc(
            torch.zeros(rows, 5120, dtype=torch.bfloat16),
            torch.zeros(rows, dtype=torch.int64),
            -1,
            torch.zeros(rows, 4, 5120, dtype=torch.bfloat16),
            torch.zeros(rows, 4),
            torch.zeros(rows, 4, 4),
            None,
            None,
            1e-6,
            is_spec_verify=True,
        )

    # Non-2D input fails closed before running MoE.
    assert moe.forward_fused_mhc(
        torch.zeros(1, 1, 5120, dtype=torch.bfloat16),
        torch.zeros(1, dtype=torch.int64),
        -1,
        torch.zeros(1, 4, 5120, dtype=torch.bfloat16),
        torch.zeros(1, 4),
        torch.zeros(1, 4, 4),
        None,
        None,
        1e-6,
        is_spec_verify=True,
    ) is None
    assert moe_calls == []

    # Missing module or missing either binding returns 0 and prevents MoE work.
    for fake_mod in (
        None,
        SimpleNamespace(dsv41_w4a8_combine_ar_mhc=lambda *_a: None),
        SimpleNamespace(dsv41_w4a8_combine_ar_mhc_max_rows=lambda _h: 204),
    ):
        monkeypatch.setitem(sys.modules, "xllm_runtime", fake_mod)
        assert replay_mod.fused_w4a8_combine_ar_mhc_max_rows(5120) == 0
        moe_calls.clear()
        assert _call(16) is None
        assert moe_calls == []

    # Disabled custom AR / !fully_connected_ / topology mismatch reports 0.
    for cap, overflow_rows, ok_rows in ((0, 1, None), (204, 205, 204), (102, 103, 102)):
        monkeypatch.setitem(
            sys.modules,
            "xllm_runtime",
            SimpleNamespace(
                dsv41_w4a8_combine_ar_mhc=lambda *_a: None,
                dsv41_w4a8_combine_ar_mhc_max_rows=lambda h, _c=cap: (queried_hidden.append(h) or _c),
            ),
        )
        moe_calls.clear()
        assert _call(overflow_rows) is None
        assert moe_calls == []
        if ok_rows is not None:
            moe_calls.clear()
            assert _call(ok_rows) is not None
            assert moe_calls == ["route", "raw", "shared", "fuse"]
    assert queried_hidden and all(h == 5120 for h in queried_hidden)


def test_p2a_ipc_prefill_allgather_shard_tail_packed_and_embedding(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.models.deepseek_v41 import _Dsv41ParallelEmbedding
    from xllm.python_v2.platforms.musa.models.deepseek_v41_attention import _gather_packed_compressed
    from xllm.python_v2.platforms.musa.ops.distributed import communication

    ipc_calls: list[tuple[tuple[int, ...], int]] = []

    def fake_ipc(
        value: torch.Tensor,
        *,
        world_size: int = 8,
        max_bytes: int = communication.IPC_ALLGATHER_MAX_BYTES,
    ) -> torch.Tensor | None:
        ipc_calls.append((tuple(value.shape), world_size))
        return torch.stack([value + rank for rank in range(world_size)], dim=0)

    monkeypatch.setattr(communication, "try_ipc_allgather", fake_ipc)
    shard = Dsv41PrefillShard(count=29, rank=7, world=8)
    local_rows = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8)
    gathered = shard.gather(local_rows)
    assert gathered.shape == (29, 8)
    assert torch.equal(gathered[:4], local_rows)
    assert torch.equal(gathered[4:8], local_rows + 1)

    tail_shard = Dsv41PrefillShard(count=32, rank=7, world=8)
    tail = tail_shard.gather_tail(local_rows, 2)
    assert tail.shape == (2, 8)
    assert torch.equal(tail, local_rows[2:4] + 7)

    keys = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6)
    indices = torch.arange(8, dtype=torch.bfloat16).reshape(4, 2) + 100
    all_keys, all_indices, packed = _gather_packed_compressed(
        keys, indices, world=8, count=29, device=torch.device("cpu")
    )
    assert packed is True
    assert all_keys.shape == (29, 6) and all_indices.shape == (29, 2)
    assert torch.equal(all_keys[4:8], keys + 1) and torch.equal(all_indices[4:8], indices + 1)

    emb = _Dsv41ParallelEmbedding(16, 64, tp_size=8, dtype=torch.bfloat16, device=torch.device("cpu"))
    with torch.no_grad():
        emb.weight.copy_(torch.arange(16 * 8, dtype=torch.bfloat16).reshape(16, 8))
    ids = torch.arange(200, dtype=torch.int64) % 16
    out = emb(ids)
    assert out.shape == (200, 64)
    assert torch.equal(out[:, :8], emb.weight[ids])
    assert torch.equal(out[:, 8:16], emb.weight[ids] + 1)
    assert ipc_calls == [((4, 8), 8), ((2, 8), 8), ((4, 8), 8), ((200, 8), 8)]


def test_p2a_try_ipc_allgather_bounds_and_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from xllm.python_v2.platforms.musa.ops.distributed import communication

    calls: list[tuple[int, int, int | None]] = []

    class _FakeRuntime:
        @staticmethod
        def dsv41_allgather(tensor: object, output: object | None = None) -> object:
            calls.append((tensor.nbytes, tensor.data_ptr(), None if output is None else output.data_ptr()))
            return tensor if output is None else output

    monkeypatch.setitem(sys.modules, "xllm_runtime", _FakeRuntime())
    cpu_tensor = torch.zeros((4, 8), dtype=torch.bfloat16)
    assert communication.try_ipc_allgather(cpu_tensor, world_size=8) is None

    class _FakeMusaTensor:
        def __init__(
            self,
            nbytes: int,
            ptr: int,
            *,
            shape: tuple[int, ...] = (4, 4),
            dtype: torch.dtype = torch.bfloat16,
            contiguous: bool = True,
        ) -> None:
            self.device = SimpleNamespace(type="musa", index=0)
            self.nbytes = nbytes
            self._ptr = ptr
            self.shape = shape
            self.dtype = dtype
            self._contiguous = contiguous

        def is_contiguous(self) -> bool:
            return self._contiguous

        def contiguous(self) -> _FakeMusaTensor:
            return self

        def data_ptr(self) -> int:
            return self._ptr

        def clone(self) -> _FakeMusaTensor:
            return _FakeMusaTensor(self.nbytes, 0, shape=self.shape, dtype=self.dtype)

    assert communication.try_ipc_allgather(_FakeMusaTensor(16, 0), world_size=3) is None
    assert communication.try_ipc_allgather(_FakeMusaTensor(16, 0), world_size=4) is not None
    assert communication.try_ipc_allgather(_FakeMusaTensor(12, 0), world_size=8) is None
    assert (
        communication.try_ipc_allgather(_FakeMusaTensor(communication.IPC_ALLGATHER_MAX_BYTES + 16, 0), world_size=8)
        is None
    )
    assert communication.try_ipc_allgather(_FakeMusaTensor(32, 4), world_size=8) is not None
    src = _FakeMusaTensor(32, 0, shape=(4, 4))
    good_out = _FakeMusaTensor(128, 64, shape=(4, 4, 4))
    bad_shape_out = _FakeMusaTensor(256, 64, shape=(8, 4, 4))
    bad_ptr_out = _FakeMusaTensor(128, 4, shape=(4, 4, 4))
    assert communication.try_ipc_allgather(src, output=bad_shape_out, world_size=4) is None
    assert communication.try_ipc_allgather(src, output=bad_ptr_out, world_size=4) is None
    assert communication.try_ipc_allgather(src, output=good_out, world_size=4) is good_out
    assert calls == [(16, 0, None), (32, 0, None), (32, 0, 64)]


def test_dsv41_pd_role_disables_q6_graphs_only_on_prefill(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.models import deepseek_v41

    captured_supported: list[bool] = []

    class _FakeQ6Graphs:
        def __init__(self, *, supported_device: bool) -> None:
            captured_supported.append(supported_device)
            self.enabled = supported_device

    monkeypatch.setattr(deepseek_v41, "Dsv41Q6Graphs", _FakeQ6Graphs)
    monkeypatch.setattr(deepseek_v41, "DeepseekV41Model", lambda *args: None)
    monkeypatch.setattr(deepseek_v41, "ColumnParallelLinear", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch, "device", lambda dev: SimpleNamespace(type=str(dev).split(":")[0]))
    monkeypatch.setattr(deepseek_v41, "merge_text_config", lambda cfg: dict(cfg))
    monkeypatch.setattr(
        deepseek_v41.DeepseekV41Config,
        "from_dict",
        staticmethod(lambda cfg: SimpleNamespace(hidden_size=16, vocab_size=32, tp_size=1)),
    )
    monkeypatch.setattr(
        deepseek_v41.DeepseekV41ForCausalLM,
        "resolve_dtype",
        staticmethod(lambda _dt: torch.bfloat16),
    )

    for role in ("PREFILL", "DECODE", "DEFAULT"):
        deepseek_v41.DeepseekV41ForCausalLM({
            "device": "musa",
            "dtype": "bfloat16",
            "enable_disagg_pd": role != "DEFAULT",
            "instance_role": role,
        })

    assert captured_supported == [False, True, True]


def test_engram_ensure_history_restores_pd_pairs_without_local_prefill() -> None:
    from xllm.python_v2.platforms.musa.models.deepseek_v41_engram import DeepseekV41Engram

    engram = DeepseekV41Engram.__new__(DeepseekV41Engram)
    engram._history_swa = None
    engram._history = None
    engram._history_pinned_pool = {}
    engram._token_map = torch.tensor([0, 10, 20, 30], dtype=torch.int64)
    swa = torch.zeros((4, 4, 2), dtype=torch.bfloat16)
    step = SimpleNamespace(
        caches=(SimpleNamespace(swa=swa),),
        engram_history=(2, 1, 7, 3),
    )
    history = engram._ensure_history(step)
    assert int(history[2].item()) == 10
    assert int(history[7].item()) == 30
    assert int(history[0].item()) == 0


def test_l11a_async_q6_engram_ordering_and_pd_decode_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.platforms.musa import deepseek_v41_verify_replay as replay_mod
    from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
        DeepseekV41AttentionStep,
        Dsv41LayerCache,
    )
    from xllm.python_v2.platforms.musa.models import deepseek_v41

    events: list[str] = []
    expected_seq = torch.tensor([7], dtype=torch.int32)
    ready_flags = torch.zeros((2,), dtype=torch.int32)
    fallback_mode = False

    class _FakeEngram:
        def __init__(self) -> None:
            self.ready_flags = ready_flags
            self.expected_seq = expected_seq

        def replay_prepare_async_start(self, *_a: object, **_kw: object):
            events.append("async_start")
            if fallback_mode:
                return None
            return SimpleNamespace(history=None, slots=None, mapped=None), {0: 4}, True

        def replay_prepare(self, *_a: object, **_kw: object):
            events.append("sync_prepare")
            return SimpleNamespace(history=None, slots=None, mapped=None), {0: 4}, False

        def replay_prepare_async_finish(self, _model: object) -> None:
            events.append("async_finish")

    class _FakeGraph:
        def replay(self) -> None:
            events.append("replay")

    caches = (Dsv41LayerCache(torch.zeros((4, 64, 1, 512)), None, None, None),)
    step = DeepseekV41AttentionStep(
        caches=caches,
        swa_table=torch.zeros((1, 257), dtype=torch.int64),
        compressed_tables={},
        query_lengths=(6,),
        context_lengths=(16390,),
        is_spec_verify=True,
        tree=object(),
    )
    entry = replay_mod.LiveVerifyGraph(
        tokens=torch.zeros((6,), dtype=torch.int64),
        positions=torch.zeros((6,), dtype=torch.int64),
        captured_step=step,
        engram=_FakeEngram(),
        graph=_FakeGraph(),
        stream=None,
        output=torch.zeros((6, 4), dtype=torch.bfloat16),
        staged_swa=(),
        staged_compressed=(),
    )
    graphs = replay_mod.Dsv41Q6Graphs(supported_device=True)
    graphs.entries[(1, 16448)] = entry
    fake_model = SimpleNamespace(
        cfg=SimpleNamespace(tp_rank=1, tp_size=8, ep_size=8),
        q6_graphs=graphs,
        model=SimpleNamespace(_pending_unified_commit=None, engram=SimpleNamespace(_is_pd_decode=True)),
    )
    monkeypatch.setattr(replay_mod, "_select_captured_capacity", lambda *_a: 16448)
    monkeypatch.setattr(torch, "musa", SimpleNamespace(current_stream=lambda *_a: None), raising=False)
    monkeypatch.setattr(replay_mod, "UnifiedGraphCommitState", lambda *a, **kw: SimpleNamespace(args=a, kwargs=kw))

    with set_forward_context(ForwardContext({})):
        replay_mod.try_live_graph(
            fake_model, torch.zeros((6,), dtype=torch.int64), torch.zeros((6,), dtype=torch.int64), None, step
        )
        assert events == ["async_start", "replay", "async_finish"]
        events.clear()
        fallback_mode = True
        replay_mod.try_live_graph(
            fake_model, torch.zeros((6,), dtype=torch.int64), torch.zeros((6,), dtype=torch.int64), None, step
        )
    assert events == ["async_start", "sync_prepare", "replay"]
    assert int(expected_seq.item()) == 0

    seen_roles: list[bool] = []
    monkeypatch.setattr(deepseek_v41, "Dsv41Q6Graphs", lambda *, supported_device: SimpleNamespace(enabled=supported_device))
    monkeypatch.setattr(deepseek_v41, "DeepseekV41Model", lambda *args: seen_roles.append(bool(args[5])))
    monkeypatch.setattr(deepseek_v41, "ColumnParallelLinear", lambda *a, **kw: None)
    monkeypatch.setattr(torch, "device", lambda dev: SimpleNamespace(type=str(dev).split(":")[0]))
    monkeypatch.setattr(deepseek_v41, "merge_text_config", lambda cfg: dict(cfg))
    monkeypatch.setattr(
        deepseek_v41.DeepseekV41Config,
        "from_dict",
        staticmethod(lambda _cfg: SimpleNamespace(hidden_size=16, vocab_size=32, tp_size=1)),
    )
    monkeypatch.setattr(deepseek_v41.DeepseekV41ForCausalLM, "resolve_dtype", staticmethod(lambda _dt: torch.bfloat16))
    for enable_pd, role in ((True, "PREFILL"), (True, "DECODE"), (False, "DECODE"), (False, "DEFAULT")):
        deepseek_v41.DeepseekV41ForCausalLM({
            "device": "musa",
            "dtype": "bfloat16",
            "enable_disagg_pd": enable_pd,
            "instance_role": role,
        })
    assert seen_roles == [False, True, False, False]


def test_unified_commit_fails_loud_when_non_engram_staged_without_cpp_op() -> None:
    from xllm.python_v2.platforms.musa.deepseek_v41_verify_commit import UnifiedGraphCommitState

    journal = SimpleNamespace(_finished=False, request_ids=("r0",))
    tree = SimpleNamespace(journal=journal, num_requests=1)
    state = SimpleNamespace(tree=tree)
    staged_swa = (StagedSwaLayer(torch.zeros((1, 2, 4)), torch.zeros((1,), dtype=torch.int64), torch.zeros((1, 4))),)
    commit = UnifiedGraphCommitState(
        staged_swa=staged_swa,
        staged_compressed=(),
        state=state,
        use_cpp_unified_commit=False,
    )
    with pytest.raises(RuntimeError, match="deepseek_v41_w6j_unified_graph_commit"):
        commit.finish(("r0",), torch.zeros((1, 6), dtype=torch.int64), torch.zeros((1,), dtype=torch.int64))
    assert journal._finished is False


def test_try_live_graph_aborts_async_engram_when_replay_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.platforms.musa import deepseek_v41_verify_replay as replay_mod
    from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
        DeepseekV41AttentionStep,
        Dsv41LayerCache,
    )

    events: list[str] = []

    class _FakeEngram:
        ready_flags = torch.zeros((2,), dtype=torch.int32)
        expected_seq = torch.tensor([9], dtype=torch.int32)

        def replay_prepare_async_start(self, *_a: object, **_kw: object):
            events.append("async_start")
            return SimpleNamespace(history=None, slots=None, mapped=None), {0: 4}, True

        def replay_prepare_async_finish(self, _model: object) -> None:
            events.append("async_finish")

        def replay_prepare_async_abort(self, _model: object) -> None:
            events.append("async_abort")

    class _BoomGraph:
        def replay(self) -> None:
            events.append("replay_boom")
            raise RuntimeError("boom")

    caches = (Dsv41LayerCache(torch.zeros((4, 64, 1, 512)), None, None, None),)
    step = DeepseekV41AttentionStep(
        caches=caches,
        swa_table=torch.zeros((1, 257), dtype=torch.int64),
        compressed_tables={},
        query_lengths=(6,),
        context_lengths=(16390,),
        is_spec_verify=True,
        tree=object(),
    )
    entry = replay_mod.LiveVerifyGraph(
        tokens=torch.zeros((6,), dtype=torch.int64),
        positions=torch.zeros((6,), dtype=torch.int64),
        captured_step=step,
        engram=_FakeEngram(),
        graph=_BoomGraph(),
        stream=None,
        output=torch.zeros((6, 4), dtype=torch.bfloat16),
        staged_swa=(),
        staged_compressed=(),
    )
    graphs = replay_mod.Dsv41Q6Graphs(supported_device=True)
    graphs.entries[(1, 16448)] = entry
    fake_model = SimpleNamespace(
        cfg=SimpleNamespace(tp_rank=0, tp_size=8, ep_size=8),
        q6_graphs=graphs,
        model=SimpleNamespace(_pending_unified_commit=None, engram=SimpleNamespace(_is_pd_decode=True)),
    )
    monkeypatch.setattr(replay_mod, "_select_captured_capacity", lambda *_a: 16448)
    monkeypatch.setattr(torch, "musa", SimpleNamespace(current_stream=lambda *_a: None), raising=False)
    with set_forward_context(ForwardContext({})), pytest.raises(RuntimeError, match="boom"):
        replay_mod.try_live_graph(
            fake_model, torch.zeros((6,), dtype=torch.int64), torch.zeros((6,), dtype=torch.int64), None, step
        )
    assert events == ["async_start", "replay_boom", "async_abort"]


def test_engram_rejects_descending_layers_and_bounds_pinned_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.models import deepseek_v41_engram as eng_mod

    cfg = SimpleNamespace(
        engram_layer_ids=(14, 1),
        engram_num_embeddings=(16, 16),
        engram_max_ngram_size=4,
        engram_head_dim=32,
        tp_size=1,
        tp_rank=0,
        hidden_size=64,
        hc_mult=4,
        engram_n_heads=8,
        engram_pad_token_id=0,
        vocab_size=32,
    )
    with pytest.raises(ValueError, match="strictly ascending"):
        eng_mod.DeepseekV41Engram(cfg, sidecar_path="unused.safetensors", device=torch.device("cpu"))

    engram = eng_mod.DeepseekV41Engram.__new__(eng_mod.DeepseekV41Engram)
    torch.nn.Module.__init__(engram)
    engram._history_pinned_pool = {}
    engram._history_swa = None
    engram._history = None
    fail_record = True

    class _FakeEvent:
        def query(self) -> bool:
            return False

        def record(self, _stream: object) -> None:
            if fail_record:
                raise RuntimeError("record_fail")

    fake_musa = SimpleNamespace(Event=_FakeEvent, current_stream=lambda _dev: None)
    monkeypatch.setattr(torch, "musa", fake_musa, raising=False)
    orig_empty = torch.empty
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *a, **kw: orig_empty(*a, **{k: v for k, v in kw.items() if k != "pin_memory"}),
    )
    with pytest.raises(RuntimeError, match="record_fail"):
        engram._upload_engram_history_async((1, 2), torch.device("cpu"))
    assert engram._history_pinned_pool[64] == []

    fail_record = False
    for _ in range(12):
        engram._upload_engram_history_async((1, 2), torch.device("cpu"))
    assert len(engram._history_pinned_pool[64]) == 8

    step = SimpleNamespace(
        caches=(SimpleNamespace(swa=torch.zeros((2, 4), dtype=torch.bfloat16)),),
        engram_history=(),
    )
    engram._ensure_history(step)
    assert engram._history_pinned_pool == {}


def test_sample_verify_runner_greedy_tree_branch_b_preslices_tp8_and_commits() -> None:
    from xllm.python_v2.platforms.musa.models.deepseek_v41_sample_verify import DeepseekV41SampleVerifyRunner

    committed: list[tuple[tuple[str, ...], list[list[int]], list[int]]] = []

    class _FakeTarget:
        cfg = SimpleNamespace(tp_rank=3, tp_size=8)
        device = torch.device("cpu")

        def finish_dsv41_tree_verify(
            self, request_ids: tuple[str, ...], accepted: torch.Tensor, winners: torch.Tensor
        ) -> None:
            committed.append((tuple(request_ids), accepted.tolist(), winners.tolist()))

        def project_greedy_tokens(self, _hidden: torch.Tensor) -> torch.Tensor:
            # Draft is [10, 11, 12, 50, 51]; target rejects 10 -> picks 50 at pos 0, matches 51 at pos 4 -> bwin=3.
            return torch.tensor([50, 99, 98, 97, 51, 77], dtype=torch.int64)

    hidden = torch.zeros((6, 16), dtype=torch.bfloat16)
    aux_hidden = torch.arange(6 * 15360, dtype=torch.float32).reshape(6, 15360)
    positions = torch.tensor([100, 101, 102, 103, 101, 102], dtype=torch.int64)
    draft_ids = torch.tensor([[10, 11, 12, 50, 51]], dtype=torch.int64)
    sp = SimpleNamespace(sampling_mode=0, logprobs=False, use_beam_search=False, is_embeddings=False)
    sampling_in = SimpleNamespace(parameters=sp, verify_draft_token_ids=draft_ids, verify_tree=True)
    state = SimpleNamespace(
        is_spec_verify=True,
        sampling=sampling_in,
        query_lengths=(6,),
        tree=SimpleNamespace(journal=SimpleNamespace(request_ids=("req-0",))),
        verify=None,
        is_graph_warmup=False,
    )
    runner = DeepseekV41SampleVerifyRunner()
    out = runner.try_verify(_FakeTarget(), (hidden, aux_hidden), positions, state)
    assert out is not None
    assert out.verified_next_tokens is not None
    assert out.verified_next_tokens.tolist() == [[50, 51, 77, -1, -1, -1]]
    assert out.verified_embeddings is not None
    assert out.verified_embeddings.shape == (1, 6, 1920)
    col_off = 3 * 1920
    torch.testing.assert_close(out.verified_embeddings[0, 1], aux_hidden[4, col_off : col_off + 1920])
    torch.testing.assert_close(out.verified_embeddings[0, 2], aux_hidden[5, col_off : col_off + 1920])
    assert committed == [(("req-0",), [[50, 51, 77, -1, -1, -1]], [3])]


def test_sample_verify_runner_nongreedy_gpu_penalty_table_init_and_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xllm.python_v2.platforms.musa.models.deepseek_v41_sample_verify import DeepseekV41SampleVerifyRunner

    committed: list[tuple[tuple[str, ...], list[list[int]]]] = []

    class _FakeTarget:
        cfg = SimpleNamespace(tp_rank=0, tp_size=1)
        device = torch.device("cpu")

        def project_local_lm_head(self, _hidden: torch.Tensor) -> torch.Tensor:
            return torch.zeros((6, 32), dtype=torch.bfloat16)

        def finish_target_verify(self, request_ids: tuple[str, ...], accepted: torch.Tensor) -> None:
            committed.append((tuple(request_ids), accepted.tolist()))

    def _fake_pen_topk(
        _logits: torch.Tensor,
        _v_off: int,
        k_pad: int,
        table: torch.Tensor,
        slots: torch.Tensor,
        freq: object,
        pres: object,
        rep: object,
        temps: object,
        bsz: int,
        q: int,
        packed_out: torch.Tensor,
    ) -> None:
        assert table.shape == (256, 32)
        assert table.dtype == torch.int16
        assert slots.tolist() == [3]
        assert isinstance(freq, torch.Tensor) and freq.tolist() == pytest.approx([0.1])
        assert isinstance(pres, torch.Tensor) and pres.tolist() == pytest.approx([0.0])
        assert isinstance(rep, torch.Tensor) and rep.tolist() == pytest.approx([1.0])
        assert isinstance(temps, torch.Tensor) and temps.shape == (6,)
        assert temps.tolist() == pytest.approx([1.0] * 6)
        assert (bsz, q) == (1, 6)
        packed_out.zero_()
        packed_out[:, :k_pad] = 0

    def _fake_merge(
        _gathered: torch.Tensor,
        _top_k: object,
        _top_p: object,
        _do_sample: object,
        _rng: object,
        _seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids = torch.full((6, 2), -1, dtype=torch.int32)
        probs = torch.zeros((6, 2), dtype=torch.float32)
        # Accept tokens 5 and 7, reject at index 2 with token 9.
        for row, tok in enumerate((5, 7, 9, 11, 12, 13)):
            ids[row, 0] = tok
            probs[row, 0] = 1.0
        return torch.tensor([5, 7, 9, 11, 12, 13], dtype=torch.int64), ids, probs

    monkeypatch.setattr(ops, "deepseek_v41_local_penalty_topk_table_bf16_out", _fake_pen_topk)
    monkeypatch.setattr(ops, "deepseek_v41_merge_topk_topp_sample", _fake_merge)

    sp = SimpleNamespace(
        sampling_mode=1,
        logprobs=False,
        use_beam_search=False,
        is_embeddings=False,
        all_valid_small_topk=True,
        max_top_k=2,
        top_k=torch.tensor([2], dtype=torch.int64),
        top_p=torch.tensor([1.0], dtype=torch.float32),
        temperatures=torch.tensor([1.0], dtype=torch.float32),
        do_sample=torch.tensor([False], dtype=torch.bool),
        frequency_penalties=torch.tensor([0.1], dtype=torch.float32),
        presence_penalties=torch.tensor([0.0], dtype=torch.float32),
        repetition_penalties=torch.tensor([1.0], dtype=torch.float32),
        penalty_slot_ids=torch.tensor([3], dtype=torch.int32),
        penalty_init_mask=torch.tensor([1], dtype=torch.uint8),
        unique_token_ids=torch.tensor([[5, 4]], dtype=torch.int64),
        unique_token_counts=torch.tensor([[2, 1]], dtype=torch.int32),
        unique_token_ids_lens=torch.tensor([2], dtype=torch.int32),
    )
    draft_ids = torch.tensor([[5, 7, 8, 10, 12]], dtype=torch.int64)
    positions = torch.arange(6, dtype=torch.int64)
    state = SimpleNamespace(
        is_spec_verify=True,
        sampling=SimpleNamespace(parameters=sp, verify_draft_token_ids=draft_ids, verify_tree=False),
        query_lengths=(6,),
        tree=None,
        verify=SimpleNamespace(request_ids=("req-pen",)),
        is_graph_warmup=False,
    )
    runner = DeepseekV41SampleVerifyRunner()
    out = runner.try_verify(_FakeTarget(), (torch.zeros((6, 8)), torch.zeros((6, 16))), positions, state)
    assert out is not None
    assert out.verified_next_tokens is not None
    assert out.verified_next_tokens.tolist() == [[5, 7, 9, -1, -1, -1]]
    assert runner._penalty_table is not None
    assert runner._penalty_table.shape == (256, 32)
    # Initial encoded counts: tok 5 -> 1+2=3, tok 4 -> 1+1=2; after accepting [5, 7, 9]: 5->4, 4->2, 7->2, 9->2.
    assert int(runner._penalty_table[3, 5].item()) == 4
    assert int(runner._penalty_table[3, 4].item()) == 2
    assert int(runner._penalty_table[3, 7].item()) == 2
    assert int(runner._penalty_table[3, 9].item()) == 2
    assert committed == [(("req-pen",), [[5, 7, 9, -1, -1, -1]])]


def test_sample_verify_runner_declines_constrained_or_large_topk_requests() -> None:
    from xllm.python_v2.platforms.musa.models.deepseek_v41_sample_verify import DeepseekV41SampleVerifyRunner

    class _ForbiddenCommitTarget:
        cfg = SimpleNamespace(tp_rank=0, tp_size=8)
        device = torch.device("cpu")

        def finish_dsv41_tree_verify(self, *_args: object) -> None:
            raise AssertionError("declined request must not commit")

        def finish_target_verify(self, *_args: object) -> None:
            raise AssertionError("declined request must not commit")

    draft_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64)
    positions = torch.arange(6, dtype=torch.int64)
    raw = (torch.zeros((6, 8)), torch.zeros((6, 16)))
    runner = DeepseekV41SampleVerifyRunner()
    sp_constrained = SimpleNamespace(
        sampling_mode=0,
        logprobs=False,
        use_beam_search=False,
        is_embeddings=False,
        filter_bitmask=torch.zeros((1, 4), dtype=torch.int32),
    )
    state_constrained = SimpleNamespace(
        is_spec_verify=True,
        sampling=SimpleNamespace(parameters=sp_constrained, verify_draft_token_ids=draft_ids, verify_tree=True),
        query_lengths=(6,),
        tree=SimpleNamespace(journal=SimpleNamespace(request_ids=("req-c",))),
        verify=None,
        is_graph_warmup=False,
    )
    assert runner.try_verify(_ForbiddenCommitTarget(), raw, positions, state_constrained) is None

    sp_large_k = SimpleNamespace(
        sampling_mode=1,
        logprobs=False,
        use_beam_search=False,
        is_embeddings=False,
        all_valid_small_topk=False,
        max_top_k=512,
        top_k=torch.tensor([512], dtype=torch.int64),
        do_sample=torch.tensor([True], dtype=torch.bool),
    )
    state_large_k = SimpleNamespace(
        is_spec_verify=True,
        sampling=SimpleNamespace(parameters=sp_large_k, verify_draft_token_ids=draft_ids, verify_tree=False),
        query_lengths=(6,),
        tree=None,
        verify=SimpleNamespace(request_ids=("req-k",)),
        is_graph_warmup=False,
    )
    assert runner.try_verify(_ForbiddenCommitTarget(), raw, positions, state_large_k) is None


def test_dsv41_forward_tree_decline_and_capture_bucket_clears_transient_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.platforms.musa import deepseek_v41_verify_replay as replay_mod
    from xllm.python_v2.platforms.musa.models import deepseek_v41
    from xllm.python_v2.platforms.musa.models.deepseek_v41_sample_verify import DeepseekV41SampleVerifyRunner

    model = object.__new__(deepseek_v41.DeepseekV41ForCausalLM)
    torch.nn.Module.__init__(model)
    model.q6_graphs = SimpleNamespace(enabled=False)
    model._sample_verify_runner = SimpleNamespace(try_verify=lambda *_a, **_kw: None)
    model.model = lambda *_a, **_kw: (torch.zeros((6, 8)), torch.zeros((6, 16)))
    model._rope_tables = lambda: (torch.zeros(1), torch.zeros(1))
    model.image_token_id = -1
    model._last_graph_local_logits = None

    positions = torch.tensor([10, 11, 12, 13, 11, 12], dtype=torch.int64)
    tree = Dsv41TreeVerify(("req-t",), positions, (10,), (6,))
    step = DeepseekV41AttentionStep(
        caches=(SimpleNamespace(swa=torch.zeros((2, 8, 16), dtype=torch.bfloat16)),),
        swa_table=torch.zeros((1, 2), dtype=torch.int32),
        compressed_tables={},
        query_lengths=(6,),
        context_lengths=(16,),
        is_spec_verify=True,
        tree=tree,
        sampling=SimpleNamespace(marker="transient"),
        is_graph_warmup=True,
    )
    with (
        set_forward_context(ForwardContext({DeepseekV41AttentionStep: step})),
        pytest.raises(RuntimeError, match="dsv41_tree_verify declined"),
    ):
        model.forward(torch.zeros((6,), dtype=torch.int64), positions)

    runner = DeepseekV41SampleVerifyRunner()
    sp = SimpleNamespace(sampling_mode=0, logprobs=False, use_beam_search=False, is_embeddings=False)
    draft_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64)
    mismatch_state = SimpleNamespace(
        is_spec_verify=True,
        sampling=SimpleNamespace(parameters=sp, verify_draft_token_ids=draft_ids, verify_tree=True),
        query_lengths=(6,),
        tree=None,
        verify=None,
        is_graph_warmup=False,
    )
    with pytest.raises(RuntimeError, match="dsv41_tree_verify mismatch"):
        runner.try_verify(
            SimpleNamespace(cfg=SimpleNamespace(tp_rank=0, tp_size=1), device=torch.device("cpu")),
            (torch.zeros((6, 8)), torch.zeros((6, 16))),
            positions,
            mismatch_state,
        )

    fake_graphs = SimpleNamespace(
        shard_indexer=False,
        graph_greedy_head=False,
        reuse_graph_logits=False,
        _graph_stream=object(),
        _graph_pool=object(),
        entries={},
        evict_lru_before_capture=lambda: None,
    )
    fake_model = SimpleNamespace(
        cfg=SimpleNamespace(tp_rank=1),
        model=lambda *_a, **_kw: torch.zeros((6, 8)),
        _rope_tables=lambda: (torch.zeros(1), torch.zeros(1)),
        image_token_id=-1,
    )
    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(replay_mod.PreparedEngram, "_prepare_with_history", lambda *_a, **_kw: (SimpleNamespace(), None))
    monkeypatch.setattr(replay_mod, "_refresh_tables", lambda *_a, **_kw: {0: 2})
    monkeypatch.setattr(replay_mod, "_ep_ipc", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(
        replay_mod,
        "_capture_verify_graph",
        lambda *_a, **_kw: (object(), object(), torch.zeros((6, 8)), (), (), False, False),
    )
    entry, _ = replay_mod._capture_bucket(
        fake_model,
        fake_graphs,
        torch.zeros((6,), dtype=torch.int64),
        positions,
        step,
        {0: step.swa_table},
        batch=1,
        capacity=128,
        columns=2,
        stage_engram_in_journal=False,
        caller=SimpleNamespace(synchronize=lambda: None),
    )
    assert entry.captured_step.sampling is None
    assert entry.captured_step.is_graph_warmup is False


def test_sample_verify_eager_high_bit_seed_and_boundary_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xllm.python_v2.platforms.musa.models.deepseek_v41_sample_verify import (
        EAGER_SEED_MIX,
        DeepseekV41SampleVerifyRunner,
    )

    seen_seeds: list[tuple[str, int]] = []

    def _fake_local_topk(
        _logits: torch.Tensor,
        _v_off: int,
        k_pad: int,
        *_args: object,
    ) -> torch.Tensor:
        return torch.zeros((6, k_pad * 2), dtype=torch.int32)

    def _fake_merge(
        _gathered: torch.Tensor,
        _tk: object,
        _tp: object,
        _ds: object,
        _rng: object,
        seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seen_seeds.append(("merge", seed))
        return (
            torch.zeros((6,), dtype=torch.int64),
            torch.zeros((6, 2), dtype=torch.int32),
            torch.full((6, 2), 0.5, dtype=torch.float32),
        )

    def _fake_tree_verify(
        _draft: torch.Tensor,
        _sids: torch.Tensor,
        _sprobs: torch.Tensor,
        _pos: torch.Tensor,
        _ds: object,
        _ua: object,
        _ur: object,
        _bwin: torch.Tensor,
        _emb: torch.Tensor,
        _override: int,
        seed: int,
    ) -> torch.Tensor:
        seen_seeds.append(("verify", seed))
        return torch.zeros((1, 6), dtype=torch.int64)

    monkeypatch.setattr(ops, "deepseek_v41_local_penalty_topk_bf16", _fake_local_topk)
    monkeypatch.setattr(ops, "deepseek_v41_merge_topk_topp_sample", _fake_merge)
    monkeypatch.setattr(ops, "deepseek_v41_sparse_tree_2b_rejection_verify", _fake_tree_verify)

    class _Target:
        def __init__(self, tp_size: int = 1, logits_dtype: torch.dtype = torch.bfloat16) -> None:
            self.cfg = SimpleNamespace(tp_rank=0, tp_size=tp_size)
            self.device = torch.device("cpu")
            self._logits_dtype = logits_dtype

        def project_local_lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
            return torch.zeros((hidden.size(0), 16), dtype=self._logits_dtype)

        def finish_target_verify(self, *_args: object) -> None:
            return None

    runner = DeepseekV41SampleVerifyRunner()
    runner._svg._seed_ready = True
    runner._svg._rng_seed = 1 << 63
    base_sp = SimpleNamespace(
        sampling_mode=1,
        logprobs=False,
        use_beam_search=False,
        is_embeddings=False,
        all_valid_small_topk=True,
        max_top_k=2,
        top_k=torch.tensor([2], dtype=torch.int64),
        top_p=torch.tensor([1.0], dtype=torch.float32),
        temperatures=torch.tensor([1.0], dtype=torch.float32),
        do_sample=torch.tensor([True], dtype=torch.bool),
    )
    draft_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64)
    positions = torch.arange(6, dtype=torch.int64)
    state = SimpleNamespace(
        is_spec_verify=True,
        sampling=SimpleNamespace(parameters=base_sp, verify_draft_token_ids=draft_ids, verify_tree=False),
        query_lengths=(6,),
        tree=None,
        verify=SimpleNamespace(request_ids=("req-s",)),
        is_graph_warmup=False,
    )
    out = runner.try_verify(_Target(), (torch.zeros((6, 8)), torch.zeros((6, 16))), positions, state)
    assert out is not None
    expected_u64 = (1 << 63) ^ 1
    assert len(seen_seeds) == 2
    for (name, got), exp_u64 in zip(
        seen_seeds, (expected_u64, expected_u64 ^ EAGER_SEED_MIX), strict=True
    ):
        assert -(1 << 63) <= got < (1 << 63), f"{name} seed out of int64 range: {got}"
        assert (got & 0xFFFFFFFFFFFFFFFF) == exp_u64

    bad_slot_sp = SimpleNamespace(**vars(base_sp), penalty_slot_ids=torch.tensor([1], dtype=torch.int64))
    bad_slot_state = SimpleNamespace(**vars(state))
    bad_slot_state.sampling = SimpleNamespace(
        parameters=bad_slot_sp, verify_draft_token_ids=draft_ids, verify_tree=False
    )
    with pytest.raises(RuntimeError, match="V41_PENALTY_TABLE_GATE_MISMATCH"):
        runner.try_verify(_Target(), (torch.zeros((6, 8)), torch.zeros((6, 16))), positions, bad_slot_state)

    # Eager boundary guards: Q != 6, world * k_pad > 2048, non-bf16 logits.
    q8_draft = torch.zeros((1, 7), dtype=torch.int64)
    q8_pos = torch.arange(8, dtype=torch.int64)
    q8_state = SimpleNamespace(
        is_spec_verify=True,
        sampling=SimpleNamespace(parameters=base_sp, verify_draft_token_ids=q8_draft, verify_tree=False),
        query_lengths=(8,),
        tree=None,
        verify=None,
        is_graph_warmup=False,
    )
    assert runner.try_verify(_Target(), (torch.zeros((8, 8)), torch.zeros((8, 16))), q8_pos, q8_state) is None
    wide_sp = SimpleNamespace(**{**vars(base_sp), "max_top_k": 256})
    wide_state = SimpleNamespace(**vars(state))
    wide_state.sampling = SimpleNamespace(parameters=wide_sp, verify_draft_token_ids=draft_ids, verify_tree=False)
    assert (
        runner.try_verify(_Target(tp_size=16), (torch.zeros((6, 8)), torch.zeros((6, 16))), positions, wide_state)
        is None
    )
    assert (
        runner.try_verify(
            _Target(logits_dtype=torch.float32), (torch.zeros((6, 8)), torch.zeros((6, 16))), positions, state
        )
        is None
    )
    pen_sp_f32 = SimpleNamespace(**vars(base_sp), penalty_slot_ids=torch.tensor([0], dtype=torch.int32))
    pen_state_f32 = SimpleNamespace(**vars(state))
    pen_state_f32.sampling = SimpleNamespace(
        parameters=pen_sp_f32, verify_draft_token_ids=draft_ids, verify_tree=False
    )
    with pytest.raises(RuntimeError, match="V41_PENALTY_TABLE_GATE_MISMATCH"):
        runner.try_verify(
            _Target(logits_dtype=torch.float32), (torch.zeros((6, 8)), torch.zeros((6, 16))), positions, pen_state_f32
        )

    # Invalid slot_id and penalty_init_mask must fail fast.
    for bad_slot in (-1, 256):
        with pytest.raises(ValueError, match="slot_id out of range"):
            runner._prepare_penalty_table(
                SimpleNamespace(penalty_slot_ids=torch.tensor([bad_slot], dtype=torch.int32)),
                1,
                16,
                0,
                torch.device("cpu"),
            )
    with pytest.raises(ValueError, match="penalty_init_mask"):
        runner._prepare_penalty_table(
            SimpleNamespace(
                penalty_slot_ids=torch.tensor([0], dtype=torch.int32),
                penalty_init_mask=torch.tensor([1], dtype=torch.int32),
            ),
            1,
            16,
            0,
            torch.device("cpu"),
        )


def test_sample_verify_svg_capture_failure_rollback_and_counter_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xllm.python_v2.model_executor.model_output import ModelOutput as V2ModelOutput
    from xllm.python_v2.platforms.musa.models.deepseek_v41_sample_verify import DeepseekV41SampleVerifyRunner

    finalize_calls: list[int] = []

    class _FakeStream:
        def synchronize(self) -> None:
            return None

    class _FakeMusa:
        @staticmethod
        def current_device() -> int:
            return 0

        @staticmethod
        def current_stream(_device: object) -> _FakeStream:
            return _FakeStream()

        @staticmethod
        def Stream(device: object = None) -> _FakeStream:
            del device
            return _FakeStream()

        @staticmethod
        def graph_pool_handle() -> object:
            return object()

        @staticmethod
        def device(_device: object) -> object:
            return nullcontext()

        @staticmethod
        def stream(_stream: object) -> object:
            return nullcontext()

        @staticmethod
        def graph(*_args: object, **_kwargs: object) -> object:
            return nullcontext()

        class MUSAGraph:
            pass

    class _FakeRuntime:
        @staticmethod
        def DeviceCaptureGuard(_dev_idx: int) -> object:
            return nullcontext()

        @staticmethod
        def finalize_dsv41_custom_allreduce_graphs() -> None:
            finalize_calls.append(1)

    monkeypatch.setattr(torch, "musa", _FakeMusa(), raising=False)
    monkeypatch.setitem(sys.modules, "xllm_runtime", _FakeRuntime())

    runner = DeepseekV41SampleVerifyRunner()
    entry = runner._svg._allocate_entry(torch.zeros((6, 16), dtype=torch.bfloat16), 1, 6, 2, 1, 0)
    local_logits = torch.arange(6 * 16, dtype=torch.float32).reshape(6, 16).to(torch.bfloat16)
    saved = local_logits.clone()

    def _mutate_then_fail(_entry: object, logits: torch.Tensor, *_args: object) -> bool:
        logits.fill_(7.0)
        return False

    monkeypatch.setattr(runner._svg, "_run_body", _mutate_then_fail)
    assert runner._svg._capture(entry, local_logits, None, 1, 6, 2, 0, 1) is False
    torch.testing.assert_close(local_logits, saved)
    assert finalize_calls == []

    def _mutate_then_raise(_entry: object, logits: torch.Tensor, *_args: object) -> bool:
        logits.fill_(-3.0)
        raise RuntimeError("boom")

    monkeypatch.setattr(runner._svg, "_run_body", _mutate_then_raise)
    with pytest.raises(RuntimeError, match="boom"):
        runner._svg._capture(entry, local_logits, None, 1, 6, 2, 0, 1)
    torch.testing.assert_close(local_logits, saved)
    assert finalize_calls == []

    # Verify eager fallback uses _eager_rng_step and never bumps _svg._step_counter.
    monkeypatch.setattr(
        ops,
        "deepseek_v41_local_penalty_topk_bf16",
        lambda _l, _vo, k_pad, *_a: torch.zeros((6, k_pad * 2), dtype=torch.int32),
    )
    monkeypatch.setattr(
        ops,
        "deepseek_v41_merge_topk_topp_sample",
        lambda *_a: (
            torch.zeros((6,), dtype=torch.int64),
            torch.zeros((6, 2), dtype=torch.int32),
            torch.full((6, 2), 0.5, dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(
        ops,
        "deepseek_v41_sparse_tree_2b_rejection_verify",
        lambda *_a: torch.zeros((1, 6), dtype=torch.int64),
    )
    runner._svg._seed_ready = True
    runner._svg._rng_seed = 42

    def _svg_fail_after_step(*_args: object, **_kwargs: object) -> None:
        runner._svg.next_step()
        return None

    monkeypatch.setattr(runner._svg, "run", _svg_fail_after_step)
    sp = SimpleNamespace(
        sampling_mode=1,
        logprobs=False,
        use_beam_search=False,
        is_embeddings=False,
        all_valid_small_topk=True,
        max_top_k=2,
        top_k=torch.tensor([2], dtype=torch.int64),
        top_p=torch.tensor([1.0], dtype=torch.float32),
        temperatures=torch.tensor([1.0], dtype=torch.float32),
        do_sample=torch.tensor([True], dtype=torch.bool),
    )
    state = SimpleNamespace(
        is_spec_verify=True,
        sampling=SimpleNamespace(
            parameters=sp,
            verify_draft_token_ids=torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64),
            verify_tree=False,
        ),
        query_lengths=(6,),
        tree=None,
        verify=SimpleNamespace(request_ids=("req-c",)),
        is_graph_warmup=False,
    )
    raw = V2ModelOutput(
        hidden_states=torch.zeros((6, 8)),
        aux_hidden_states=torch.zeros((6, 16)),
        precomputed_local_logits=torch.zeros((6, 16), dtype=torch.bfloat16),
    )
    out = runner.try_verify(
        SimpleNamespace(
            cfg=SimpleNamespace(tp_rank=0, tp_size=1),
            device=torch.device("cpu"),
            finish_target_verify=lambda *_a: None,
        ),
        raw,
        torch.arange(6, dtype=torch.int64),
        state,
        is_graph_output=True,
    )
    assert out is not None
    assert runner._svg._step_counter == 1
    assert runner._eager_rng_step == 1


def test_svg_pack_params_buffer_layout_matches_kernel_abi() -> None:
    from xllm.python_v2.platforms.musa.models.deepseek_v41_sample_verify import (
        DeepseekV41SampleVerifyRunner,
        _pack_params_into_buffer,
    )

    runner = DeepseekV41SampleVerifyRunner()
    batch_size, query_width, k_pad, pen_max_slots = 3, 6, 4, 8
    entry = runner._svg._allocate_entry(
        torch.zeros((batch_size * query_width, 16), dtype=torch.bfloat16),
        batch_size,
        query_width,
        k_pad,
        1,
        0,
    )
    buf = bytearray(entry.param_bytes)
    seed = 0x11223344AABBCCDD
    step = 0x0102030405060708
    # Mix None defaults, length-1 broadcast, bf16/fp32 tensors, and out-of-range slots.
    _pack_params_into_buffer(
        buf,
        entry.param_offsets,
        top_k=torch.tensor([2], dtype=torch.int64),
        top_p=torch.tensor([0.75, 0.5], dtype=torch.float32),
        temps=torch.tensor([0.5, 1.5], dtype=torch.bfloat16),
        do_sample=torch.tensor([False, True, True], dtype=torch.bool),
        freq=torch.tensor([0.25], dtype=torch.float32),
        pres=None,
        rep=torch.tensor([1.0, 1.25, 1.5], dtype=torch.bfloat16),
        slot_ids=torch.tensor([2, -1, 8], dtype=torch.int32),
        batch_size=batch_size,
        query_width=query_width,
        k_pad=k_pad,
        pen_max_slots=pen_max_slots,
        seed=seed,
        step=step,
    )
    # Copy packed bytes into entry.param_blob so every tensor view offset is verified end-to-end.
    entry.param_blob.copy_(torch.frombuffer(buf, dtype=torch.uint8, count=entry.param_bytes))
    assert entry.ds_b.tolist() == [False, True, True]
    assert entry.freq_b.tolist() == pytest.approx([0.25, 0.25, 0.25])
    assert entry.pres_b.tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert entry.rep_b.tolist() == pytest.approx([1.0, 1.25, 1.5])
    assert entry.slot_b.tolist() == [2, -1, -1]
    assert entry.top_k.tolist() == [2] * (batch_size * query_width)
    assert entry.top_p.tolist() == pytest.approx(
        [0.75] * query_width + [0.5] * query_width + [0.75] * query_width
    )
    assert entry.temps.tolist() == pytest.approx(
        [0.5] * query_width + [1.5] * query_width + [0.5] * query_width
    )
    assert entry.ds_m.tolist() == [False] * query_width + [True] * (2 * query_width)
    expected_rng = [
        seed & 0xFFFFFFFF,
        (seed >> 32) & 0xFFFFFFFF,
        step & 0xFFFFFFFF,
        (step >> 32) & 0xFFFFFFFF,
        0,
        0,
        0,
        0,
    ]
    assert [int(v) & 0xFFFFFFFF for v in entry.rng_meta.tolist()] == expected_rng

    # Short slot_ids (len < batch_size) must fill -1 instead of broadcasting, and None fields use defaults.
    buf2 = bytearray(entry.param_bytes)
    _pack_params_into_buffer(
        buf2,
        entry.param_offsets,
        top_k=None,
        top_p=None,
        temps=None,
        do_sample=None,
        freq=None,
        pres=None,
        rep=None,
        slot_ids=torch.tensor([3, 4], dtype=torch.int32),
        batch_size=batch_size,
        query_width=query_width,
        k_pad=k_pad,
        pen_max_slots=pen_max_slots,
        seed=7,
        step=9,
    )
    entry.param_blob.copy_(torch.frombuffer(buf2, dtype=torch.uint8, count=entry.param_bytes))
    assert entry.slot_b.tolist() == [-1, -1, -1]
    assert entry.top_k.tolist() == [k_pad] * (batch_size * query_width)
    assert entry.top_p.tolist() == pytest.approx([1.0] * (batch_size * query_width))
    assert entry.temps.tolist() == pytest.approx([1.0] * (batch_size * query_width))
    assert entry.ds_m.tolist() == [True] * (batch_size * query_width)
    assert entry.ds_b.tolist() == [True, True, True]
    assert entry.freq_b.tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert entry.pres_b.tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert entry.rep_b.tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_d2h_ring_syncs_previous_event_after_exception_wraparound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import xllm.python_v2.platforms.musa.models.deepseek_v41_sample_verify as sv_mod
    from xllm.python_v2.model_executor.model_output import ModelOutput as V2ModelOutput
    from xllm.python_v2.platforms.musa.models.deepseek_v41_sample_verify import (
        DeepseekV41SampleVerifyRunner,
        _SvgResult,
    )

    events: list[object] = []
    inject = {"event_create": False, "win_copy": False}
    copy_calls: list[str] = []

    class _FakeEvent:
        def __init__(self, device: object = None) -> None:
            if inject["event_create"]:
                raise RuntimeError("injected event init failure")
            self.device = device
            self.sync_calls = 0
            self.record_calls = 0
            self.fail_sync = False
            self.idx = len(events)
            events.append(self)

        def record(self, _stream: object = None) -> None:
            self.record_calls += 1

        def synchronize(self) -> None:
            self.sync_calls += 1
            if self.fail_sync:
                raise RuntimeError("injected sync failure")

    class _FakeMusa:
        @staticmethod
        def Event(device: object = None) -> _FakeEvent:
            return _FakeEvent(device=device)

        @staticmethod
        def current_stream(_device: object) -> object:
            return object()

        @staticmethod
        def device(_device: object) -> object:
            return nullcontext()

    monkeypatch.setattr(torch, "musa", _FakeMusa(), raising=False)

    runner = DeepseekV41SampleVerifyRunner()
    fake_dev = SimpleNamespace(type="musa", index=0)
    fake_tokens = SimpleNamespace(device=fake_dev, numel=lambda: 6, shape=(1, 6))
    fake_wins = SimpleNamespace(device=fake_dev, numel=lambda: 1, shape=(1,))
    step_idx = [0]

    class _FakePinnedBuf:
        def __init__(self, slot: int, kind: str) -> None:
            self.slot = slot
            self.kind = kind

        def numel(self) -> int:
            return 256

        def narrow(self, *_args: int) -> object:
            return self

        def view(self, *_args: object) -> object:
            return self

        def copy_(self, _src: object, non_blocking: bool = False) -> None:
            assert non_blocking is True
            copy_calls.append(f"{self.kind}:{self.slot}")
            # When wrapping back to slot 0, its prior event must already be synced.
            if self.kind == "next" and self.slot == 0 and step_idx[0] >= 8:
                assert events[0].sync_calls >= 1
            if self.kind == "win" and self.slot == 0 and inject["win_copy"]:
                raise RuntimeError("injected win D2H failure")

    for s in range(8):
        runner._next_tokens_pin_ring[s] = _FakePinnedBuf(s, "next")  # type: ignore[assignment]
        runner._branch_wins_pin_ring[s] = _FakePinnedBuf(s, "win")  # type: ignore[assignment]

    # 1) Cold event creation failure must abort before emitting any non_blocking D2H copy.
    inject["event_create"] = True
    with pytest.raises(RuntimeError, match="injected event init failure"):
        runner._enqueue_outputs_d2h(fake_tokens, fake_wins)  # type: ignore[arg-type]
    assert copy_calls == []
    assert runner._d2h_events[0] is None
    inject["event_create"] = False

    # 2) Exception on win copy after next copy still records event in finally and syncs on wraparound.
    runner._d2h_seq = 0
    inject["win_copy"] = True
    with pytest.raises(RuntimeError, match="injected win D2H failure"):
        runner._enqueue_outputs_d2h(fake_tokens, fake_wins)  # type: ignore[arg-type]
    inject["win_copy"] = False
    assert runner._d2h_events[0] is events[0]
    assert events[0].record_calls == 1
    assert events[0].sync_calls == 0

    for i in range(1, 9):
        step_idx[0] = i
        runner._enqueue_outputs_d2h(fake_tokens, fake_wins)  # type: ignore[arg-type]
    assert events[0].sync_calls == 1
    assert events[0].record_calls == 2

    # 3) try_verify() must synchronize d2h_event in finally if preslice raises,
    #    and must NOT double-synchronize if d2h_event.synchronize() itself raises.
    sp = SimpleNamespace(
        sampling_mode=1,
        logprobs=False,
        use_beam_search=False,
        is_embeddings=False,
        all_valid_small_topk=True,
        max_top_k=2,
        top_k=torch.tensor([2], dtype=torch.int64),
        top_p=torch.tensor([1.0], dtype=torch.float32),
        temperatures=torch.tensor([1.0], dtype=torch.float32),
        do_sample=torch.tensor([True], dtype=torch.bool),
    )
    state = SimpleNamespace(
        is_spec_verify=True,
        sampling=SimpleNamespace(
            parameters=sp,
            verify_draft_token_ids=torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64),
            verify_tree=False,
        ),
        query_lengths=(6,),
        tree=None,
        verify=SimpleNamespace(request_ids=("req-exc",)),
        is_graph_warmup=False,
    )
    raw = V2ModelOutput(
        hidden_states=torch.zeros((6, 8)),
        aux_hidden_states=torch.zeros((6, 16)),
        precomputed_local_logits=torch.zeros((6, 16), dtype=torch.bfloat16),
    )
    target = SimpleNamespace(cfg=SimpleNamespace(tp_rank=0, tp_size=1), device=torch.device("cpu"))

    runner2 = DeepseekV41SampleVerifyRunner()
    d2h_ev = _FakeEvent()
    monkeypatch.setattr(
        runner2._svg,
        "run",
        lambda *_a, **_kw: _SvgResult(
            next_tokens=torch.zeros((1, 6), dtype=torch.int64),
            branch_b_wins=torch.zeros((1,), dtype=torch.int64),
            slot_ids_dev=torch.zeros((1,), dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        runner2,
        "_enqueue_outputs_d2h",
        lambda *_a, **_kw: (torch.zeros((1, 6), dtype=torch.int64), None, d2h_ev),
    )
    monkeypatch.setattr(
        sv_mod,
        "_preslice_tp8_verify_embeddings",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("injected preslice failure")),
    )
    with pytest.raises(RuntimeError, match="injected preslice failure"):
        runner2.try_verify(target, raw, torch.arange(6, dtype=torch.int64), state, is_graph_output=True)
    assert d2h_ev.sync_calls == 1

    d2h_ev2 = _FakeEvent()
    d2h_ev2.fail_sync = True
    monkeypatch.setattr(
        runner2,
        "_enqueue_outputs_d2h",
        lambda *_a, **_kw: (torch.zeros((1, 6), dtype=torch.int64), None, d2h_ev2),
    )
    monkeypatch.setattr(
        sv_mod,
        "_preslice_tp8_verify_embeddings",
        lambda aux, *_a, **_kw: aux,
    )
    with pytest.raises(RuntimeError, match="injected sync failure"):
        runner2.try_verify(target, raw, torch.arange(6, dtype=torch.int64), state, is_graph_output=True)
    assert d2h_ev2.sync_calls == 1

    # 4) SVG-miss fallback must narrow penalty_slot_ids to batch_size and make it contiguous.
    seen_slots: list[torch.Tensor] = []

    def _fake_pen_topk_miss(
        _logits: torch.Tensor,
        _v_off: int,
        k_pad: int,
        _table: torch.Tensor,
        slots: torch.Tensor,
        *_args: object,
    ) -> None:
        assert slots.shape == (1,)
        assert slots.is_contiguous()
        assert slots.dtype == torch.int32
        seen_slots.append(slots.clone())
        _args[-1].zero_()  # type: ignore[union-attr]

    monkeypatch.setattr(ops, "deepseek_v41_local_penalty_topk_table_bf16_out", _fake_pen_topk_miss)
    monkeypatch.setattr(
        ops,
        "deepseek_v41_merge_topk_topp_sample",
        lambda *_a: (
            torch.zeros((6,), dtype=torch.int64),
            torch.full((6, 2), -1, dtype=torch.int32),
            torch.zeros((6, 2), dtype=torch.float32),
        ),
    )
    runner3 = DeepseekV41SampleVerifyRunner()
    monkeypatch.setattr(runner3._svg, "run", lambda *_a, **_kw: None)
    monkeypatch.setattr(runner3, "_prepare_penalty_table", lambda *_a, **_kw: None)
    runner3._penalty_table = torch.zeros((256, 16), dtype=torch.int16)
    wide_slots = torch.tensor([5, 99, 7, 88], dtype=torch.int32)[::2]  # non-contiguous, len=2 > B=1
    assert not wide_slots.is_contiguous()
    sp_miss = SimpleNamespace(
        sampling_mode=1,
        logprobs=False,
        use_beam_search=False,
        is_embeddings=False,
        all_valid_small_topk=True,
        max_top_k=2,
        top_k=torch.tensor([2], dtype=torch.int64),
        top_p=torch.tensor([1.0], dtype=torch.float32),
        temperatures=torch.tensor([1.0], dtype=torch.float32),
        do_sample=torch.tensor([False], dtype=torch.bool),
        frequency_penalties=torch.tensor([0.1], dtype=torch.float32),
        presence_penalties=torch.tensor([0.0], dtype=torch.float32),
        repetition_penalties=torch.tensor([1.0], dtype=torch.float32),
        penalty_slot_ids=wide_slots,
        penalty_init_mask=torch.tensor([0], dtype=torch.uint8),
    )
    state_miss = SimpleNamespace(
        is_spec_verify=True,
        sampling=SimpleNamespace(
            parameters=sp_miss,
            verify_draft_token_ids=torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64),
            verify_tree=False,
        ),
        query_lengths=(6,),
        tree=None,
        verify=SimpleNamespace(request_ids=("req-miss",)),
        is_graph_warmup=False,
    )
    runner3.try_verify(
        SimpleNamespace(
            cfg=SimpleNamespace(tp_rank=0, tp_size=1),
            device=torch.device("cpu"),
            finish_target_verify=lambda *_a: None,
        ),
        raw,
        torch.arange(6, dtype=torch.int64),
        state_miss,
        is_graph_output=True,
    )
    assert len(seen_slots) == 1
    assert seen_slots[0].tolist() == [5]


def test_moe_local_fp8_requires_matching_scale_and_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import xllm.python_v2.platforms.musa.models.deepseek_v41_moe as moe_mod

    pack_calls: list[float] = []

    def _fake_pack(_hidden: object, scale: float) -> object:
        pack_calls.append(scale)
        raise RuntimeError("pack_gather_fp8 called")

    monkeypatch.setattr(moe_mod.ops, "deepseek_v41_pack_gather_fp8", _fake_pack)
    monkeypatch.setattr(moe_mod, "_allgather_packed_fp8_gate", lambda *_a: (_ for _ in ()).throw(RuntimeError("used_local_fp8")))

    musa0 = SimpleNamespace(type="musa", index=0)
    musa1 = SimpleNamespace(type="musa", index=1)

    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, device: object) -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = device

        def size(self, dim: int) -> int:
            return self.shape[dim]

        def numel(self) -> int:
            out = 1
            for s in self.shape:
                out *= s
            return out

        def is_contiguous(self) -> bool:
            return True

        def contiguous(self) -> _FakeTensor:
            return self

        def reshape(self, *_args: int) -> _FakeTensor:
            return self

    moe = object.__new__(moe_mod.DeepseekV41MoE)
    moe.cfg = SimpleNamespace(hidden_size=16, tp_size=8)
    moe._gate_up_input_scale = 0.25
    moe._down_input_scale = 0.5
    moe._ragged_provider = object()
    moe._ragged_min_rows = 1
    moe._prefill_bf16_reduce = False
    moe._prefill_alloc_warmup = False
    moe._prefill_fp8_ep_gather = True
    moe._has_common_gather_scale = lambda _dev: True
    moe._fuse_fp8_gate_ag = True
    moe._has_pack_fp8_gate_u8 = True
    moe._has_unpack_fp8_gate_u8 = True
    moe._route = lambda *_a: (
        _FakeTensor((1, 2), torch.float32, musa0),
        _FakeTensor((1, 2), torch.int32, musa0),
    )
    monkeypatch.setattr(moe_mod.ops, "deepseek_v41_prefill_pack_fp8_gate_u8", lambda *_a: None)

    hidden = _FakeTensor((1, 16), torch.bfloat16, musa0)
    ids = _FakeTensor((1,), torch.int64, musa0)
    shard = SimpleNamespace(world=8, count=1, pad=lambda t: t)

    # Matching scale + device skips pack_gather_fp8 and reuses local_fp8 directly.
    with pytest.raises(RuntimeError, match="used_local_fp8"):
        moe.forward(
            hidden,  # type: ignore[arg-type]
            ids,  # type: ignore[arg-type]
            shard=shard,  # type: ignore[arg-type]
            local_fp8=_FakeTensor((1, 16), torch.uint8, musa0),  # type: ignore[arg-type]
            local_fp8_scale=0.25,
        )
    assert pack_calls == []

    # Scale mismatch forces fallback to pack_gather_fp8.
    with pytest.raises(RuntimeError, match="pack_gather_fp8 called"):
        moe.forward(
            hidden,  # type: ignore[arg-type]
            ids,  # type: ignore[arg-type]
            shard=shard,  # type: ignore[arg-type]
            local_fp8=_FakeTensor((1, 16), torch.uint8, musa0),  # type: ignore[arg-type]
            local_fp8_scale=0.5,
        )
    assert pack_calls == [0.25]

    # Device mismatch forces fallback to pack_gather_fp8.
    with pytest.raises(RuntimeError, match="pack_gather_fp8 called"):
        moe.forward(
            hidden,  # type: ignore[arg-type]
            ids,  # type: ignore[arg-type]
            shard=shard,  # type: ignore[arg-type]
            local_fp8=_FakeTensor((1, 16), torch.uint8, musa1),  # type: ignore[arg-type]
            local_fp8_scale=0.25,
        )
    assert pack_calls == [0.25, 0.25]


def test_device_events_probes_signature_per_event_class() -> None:
    from contextlib import nullcontext

    from xllm.python_v2.platforms.musa import device_events

    class _EventWithDevice:
        def __init__(self, device: object = None) -> None:
            self.device = device

    class _EventNoArgs:
        def __init__(self) -> None:
            self.device = None

    class _BackendWithDevice:
        Event = _EventWithDevice

        @staticmethod
        def device(_dev: object) -> object:
            return nullcontext()

    class _BackendNoArgs:
        Event = _EventNoArgs

    dev = torch.device("cpu")
    ev_with_dev = device_events.create_device_event(dev, backend=_BackendWithDevice())
    ev_no_args = device_events.create_device_event(dev, backend=_BackendNoArgs())
    assert isinstance(ev_with_dev, _EventWithDevice)
    assert ev_with_dev.device == dev
    assert isinstance(ev_no_args, _EventNoArgs)
    assert ev_no_args.device is None


def test_deepseek_v41_vision_exposes_valid_unconcatenated_input_keys() -> None:
    from xllm.python_v2.platforms.musa.models.deepseek_v41_vision import DeepseekV41Vision

    keys = DeepseekV41Vision.unconcatenated_input_keys
    assert not isinstance(keys, (str, bytes, dict))
    assert tuple(keys) == ("pixel_values",)
    assert all(isinstance(k, str) for k in keys)


def test_ced_tail_source_kv_commits_full_swa_range_for_prefix_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Layer 20 CED tail source-KV and cache-only early exit must commit all [start..context-1] SWA keys."""
    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import Dsv41LayerCache
    from xllm.python_v2.platforms.musa.models import deepseek_v41 as model_mod
    from xllm.python_v2.platforms.musa.ops.distributed import communication

    def _scatter_sim(cache_swa: torch.Tensor, table: torch.Tensor, start_pos: int, values: torch.Tensor) -> None:
        block_rows = cache_swa.size(1)
        table_blocks = table.size(1)
        for i in range(values.size(0)):
            pos = start_pos + i
            blk = int(table[0, (pos // block_rows) % table_blocks].item())
            if blk >= 0:
                cache_swa[blk, pos % block_rows, 0].copy_(values[i])

    # 1. _attend_request prepublished_source_kv: prefix-cache continuation (POC0080 geometry: start=25600, n_full=2512).
    window = 128
    block_rows = 128
    full_start = 25600
    n_full = 2512
    context = full_start + n_full
    num_blocks = (context + block_rows - 1) // block_rows
    swa_cache = torch.full((num_blocks, block_rows, 1, 4), -1024.0, dtype=torch.bfloat16)
    swa_table = torch.arange(num_blocks, dtype=torch.int32).unsqueeze(0)
    all_keys = torch.arange(full_start, context, dtype=torch.bfloat16).unsqueeze(1).repeat(1, 4)
    events: list[str] = []

    def _fake_ring_read(*_args: object) -> torch.Tensor:
        events.append("ring_read")
        return torch.zeros((window, 4), dtype=torch.bfloat16)

    def _fake_picks(
        pos: torch.Tensor,
        topk: torch.Tensor | None,
        picks_start: int,
        swa_floor: int,
        win: int,
        base_rows: int,
        comp_rows: int,
    ) -> torch.Tensor:
        del topk, swa_floor, comp_rows
        assert picks_start == context - window
        assert base_rows == 2 * win
        return (pos - (picks_start - win)).reshape(-1, 1)

    def _fake_scatter(cache_swa: torch.Tensor, table: torch.Tensor, start_pos: int, values: torch.Tensor) -> None:
        events.append(f"scatter:{start_pos}:{values.size(0)}")
        _scatter_sim(cache_swa, table, start_pos, values)

    monkeypatch.setattr(ops, "deepseek_v41_paged_ring_read", _fake_ring_read)
    monkeypatch.setattr(ops, "deepseek_v41_swa_prefill_sparse_picks", _fake_picks)
    monkeypatch.setattr(ops, "deepseek_v41_scatter_wide_prefill_cache_native", _fake_scatter)

    target = SimpleNamespace(
        layer_id=20,
        source_layer=20,
        compress_ratio=1,
        owns_compressor=True,
        owns_indexer=False,
        _skip_dummy_ring_cat=True,
        cfg=SimpleNamespace(window_size=window),
    )

    def _fake_sparse_attn(query: torch.Tensor, rows: torch.Tensor, picks: torch.Tensor) -> torch.Tensor:
        del query
        events.append(f"sparse_attn:{rows.size(0)}")
        # Cache must not yet have been scattered before attention finishes.
        assert swa_cache[full_start // block_rows, 0, 0, 0].item() == -1024.0
        return rows[picks.flatten()]

    target._sparse_attention = _fake_sparse_attn
    compressed_keys = torch.zeros((context, 4), dtype=torch.bfloat16)
    step = DeepseekV41AttentionStep(
        caches=(),
        swa_table=swa_table,
        compressed_tables={1: swa_table},
        query_lengths=(window,),
        context_lengths=(context,),
        is_spec_verify=False,
    )
    step.request_state[0].source_layer = 20
    step.request_state[0].keys = compressed_keys
    step.request_state[0].topk = torch.zeros((window, 1), dtype=torch.int32)
    q_pos = torch.arange(context - window, context, dtype=torch.int64)
    dummy_q = torch.zeros((window, 4), dtype=torch.bfloat16)
    out = DeepseekV41Attention._attend_request(
        target,
        dummy_q,
        dummy_q,
        dummy_q,
        dummy_q,
        q_pos,
        torch.zeros((context, 2)),
        Dsv41LayerCache(swa_cache, None, None, None),
        step,
        0,
        prepublished_source_kv=(all_keys, full_start, 0),
    )
    assert events == [f"sparse_attn:{2 * window + context}", f"scatter:{full_start}:{n_full}"]
    torch.testing.assert_close(out, all_keys[-window:])
    # Verify every single position in [full_start .. context - 1] (including prefix-hit region [25600..27855]) is committed.
    for pos in range(full_start, context):
        slot_val = swa_cache[pos // block_rows, pos % block_rows, 0]
        assert not torch.equal(slot_val, torch.full_like(slot_val, -1024.0)), f"unwritten SWA slot at pos={pos}"
        torch.testing.assert_close(slot_val, all_keys[pos - full_start])

    # 2. Ring-safety when window < n_full < 2 * window and start > 0: past must be read BEFORE scattering all_keys.
    events.clear()
    n_short = 200
    short_start = 9800
    short_ctx = short_start + n_short
    ring_table = torch.tensor([[0, 1]], dtype=torch.int32)
    ring_cache = torch.full((2, block_rows, 1, 4), -1024.0, dtype=torch.bfloat16)
    short_keys = torch.arange(n_short, dtype=torch.bfloat16).unsqueeze(1).repeat(1, 4)
    monkeypatch.setattr(
        ops,
        "deepseek_v41_swa_prefill_sparse_picks",
        lambda pos, _tk, ps, _fl, win, base_rows, _cr: (
            assert_eq((ps, base_rows), (short_start, window + n_short)),
            (pos - (ps - win)).reshape(-1, 1),
        )[1],
    )

    def assert_eq(a: object, b: object) -> None:
        assert a == b, f"{a!r} != {b!r}"

    target._sparse_attention = lambda _q, rows, picks: (events.append("sparse_attn"), rows[picks.flatten()])[1]
    step_short = DeepseekV41AttentionStep(
        caches=(),
        swa_table=ring_table,
        compressed_tables={1: ring_table},
        query_lengths=(window,),
        context_lengths=(short_ctx,),
        is_spec_verify=False,
    )
    step_short.request_state[0].source_layer = 20
    step_short.request_state[0].keys = torch.zeros((short_ctx, 4), dtype=torch.bfloat16)
    step_short.request_state[0].topk = torch.zeros((window, 1), dtype=torch.int32)
    DeepseekV41Attention._attend_request(
        target,
        dummy_q,
        dummy_q,
        dummy_q,
        dummy_q,
        torch.arange(short_ctx - window, short_ctx, dtype=torch.int64),
        torch.zeros((short_ctx, 2)),
        Dsv41LayerCache(ring_cache, None, None, None),
        step_short,
        0,
        prepublished_source_kv=(short_keys, short_start, 0),
    )
    assert events == ["ring_read", "sparse_attn", f"scatter:{short_start}:{n_short}"]

    # 3. End-to-end DeepseekV41Model CED source-KV transition for both cache_only=True and cache_only=False
    #    with unaligned sharded n_full (19 tokens across world=2, start=8, window=4, block_rows=4).
    m_window = 4
    m_block = 4
    m_start = 8
    m_n = 19
    m_ctx = m_start + m_n
    m_blocks = (m_ctx + m_block - 1) // m_block
    cfg = SimpleNamespace(
        vocab_size=64,
        hidden_size=16,
        n_layers=2,
        window_size=m_window,
        index_topk=4,
        candidate_source_layer_id=-1,
        candidate_topk_blocks=4,
        candidate_block_size=4,
        layers_to_capture=(1,),
        engram_layer_ids=(),
        hc_mult=4,
        rms_norm_eps=1e-6,
        tp_size=2,
        tp_rank=1,
        ep_size=2,
        ep_rank=1,
    )
    for cache_only in (True, False):
        m = model_mod.DeepseekV41Model.__new__(model_mod.DeepseekV41Model)
        torch.nn.Module.__init__(m)
        m.cfg = cfg
        m.embed_tokens = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16)
        torch.manual_seed(7)
        m.embed_tokens.weight.data.normal_()
        m.norm = model_mod.RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=torch.bfloat16, device=torch.device("cpu"))
        m.engram = None
        m._partition_end = 1
        m._replay_layer = 1
        m._ced_tail_source_kv = True
        m._zerocopy_prefill_tail = False
        m._has_init_mhc_hidden_pre = False
        m._capture_layer_set = frozenset((1,))
        m._engram_layer_set = frozenset()
        m._last_layer_idx = 1
        m._mk_late_cross_layer_norm = False
        m._mk_late_l39_last1 = False
        m._pending_verify = None
        m._pending_tree = None
        m._pending_unified_commit = None

        l0 = model_mod.DeepseekV41DecoderLayer.__new__(model_mod.DeepseekV41DecoderLayer)
        torch.nn.Module.__init__(l0)
        l0.layer_id = 0
        l0._fast_prefill_post = False
        l0.input_norm = model_mod.RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=torch.bfloat16, device=torch.device("cpu"))
        l0.moe = SimpleNamespace(_has_ragged_backend=lambda *_a: True, _prefill_bf16_reduce=True)
        l0.attention = DeepseekV41Attention.__new__(DeepseekV41Attention)
        torch.nn.Module.__init__(l0.attention)
        l0.attention.layer_id = 0
        l0.attention.owns_compressor = True
        l0.attention.compress_ratio = 1
        l0.attention.source_layer = 0
        l0.attention.cfg = cfg

        l1 = model_mod.DeepseekV41DecoderLayer.__new__(model_mod.DeepseekV41DecoderLayer)
        torch.nn.Module.__init__(l1)
        l1.layer_id = 1
        l1._fast_prefill_post = False
        l1.input_norm = model_mod.RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=torch.bfloat16, device=torch.device("cpu"))
        l1.moe = SimpleNamespace(_has_ragged_backend=lambda *_a: True, _prefill_bf16_reduce=True)
        l1.attention = SimpleNamespace(compress_ratio=1)
        m.layers = torch.nn.ModuleList([l0, l1])

        # Build rank-0 and rank-1 sharded tensors so tp_all_gather returns the exact full [m_n, ...] tensor.
        full_ids = torch.arange(m_n, dtype=torch.int64)
        full_pos = torch.arange(m_start, m_ctx, dtype=torch.int64)
        full_emb = m.embed_tokens(full_ids)
        full_hidden = full_emb.unsqueeze(1).expand(-1, 4, -1).contiguous()
        full_pre = torch.zeros((m_n, 4), dtype=torch.float32)
        full_pre[:, 0] = 1.0
        full_norm = m.layers[0].input_norm(model_mod._collapse_hc(full_hidden, full_pre))
        shard0 = Dsv41PrefillShard(m_n, 0, 2)
        shard1 = Dsv41PrefillShard(m_n, 1, 2)
        assert shard1.valid < shard1.width  # verifies non-divisible n_full padding handling!

        # Mock deterministic compute_keys_only: row value encodes (token_norm_sum, position)
        def _fake_compute_keys(
            hidden_in: torch.Tensor, pos_in: torch.Tensor, _rope: torch.Tensor
        ) -> torch.Tensor:
            if hidden_in.size(0) == 0:
                return hidden_in.new_empty((0, 4))
            return torch.stack(
                (
                    pos_in.to(torch.bfloat16),
                    hidden_in[:, 0],
                    hidden_in[:, 1],
                    hidden_in[:, 2],
                ),
                dim=1,
            )

        expected_all_keys = _fake_compute_keys(full_norm, full_pos, torch.zeros((m_ctx, 2)))
        r0_keys = shard0.pad(_fake_compute_keys(full_norm.narrow(0, shard0.start, shard0.valid), full_pos.narrow(0, shard0.start, shard0.valid), torch.zeros((m_ctx, 2))))
        r0_hidden = shard0.select(full_hidden)
        r0_pre = shard0.select(full_pre)
        r0_norm = shard0.select(full_norm)

        def _fake_tp_ag(val: torch.Tensor, *, dim: int, world_size: int) -> torch.Tensor:
            assert dim == 0 and world_size == 2
            if val.shape == (shard1.width, 4) and val.dtype == torch.float32:
                return torch.cat((r0_pre, val), dim=0)
            if val.shape == (shard1.width, 4):
                return torch.cat((r0_keys, val), dim=0)
            if val.shape == (m_window, 4, 16):
                return torch.cat((val, val), dim=0)
            if val.shape == (m_window, 4):
                return torch.cat((val, val), dim=0)
            if val.shape == (m_window, 16):
                return torch.cat((val, val), dim=0)
            if val.shape == (shard1.width, 4, 16):
                return torch.cat((r0_hidden, val), dim=0)
            if val.shape == (shard1.width, 16):
                return torch.cat((r0_norm, val), dim=0)
            raise AssertionError(f"Unexpected tp_all_gather shape {tuple(val.shape)} dtype={val.dtype}")

        monkeypatch.setattr(communication, "tp_all_gather", _fake_tp_ag)
        monkeypatch.setattr(communication, "try_ipc_allgather", lambda *_a, **_kw: None)
        monkeypatch.setattr(m.layers[0].attention, "publish_source_kv_only", lambda *_a, **_kw: None)
        monkeypatch.setattr(m.layers[0].attention, "compute_keys_only", _fake_compute_keys)

        model_swa = torch.full((m_blocks, m_block, 1, 4), -1024.0, dtype=torch.bfloat16)
        model_table = torch.arange(m_blocks, dtype=torch.int32).unsqueeze(0)
        scatter_records: list[tuple[int, int]] = []

        def _model_scatter(cache_swa: torch.Tensor, table: torch.Tensor, start_pos: int, values: torch.Tensor) -> None:
            scatter_records.append((start_pos, values.size(0)))
            _scatter_sim(cache_swa, table, start_pos, values)

        monkeypatch.setattr(ops, "deepseek_v41_scatter_wide_prefill_cache_native", _model_scatter)

        def _fake_l0_forward(
            _self_layer: object,
            hidden_in: torch.Tensor,
            carried_pre_in: torch.Tensor,
            *_a: object,
            prepublished_source_kv: tuple[torch.Tensor, int, int] | None = None,
            **_kw: object,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            assert prepublished_source_kv is not None
            keys_arg, start_arg, _floor = prepublished_source_kv
            assert start_arg == m_start and keys_arg.size(0) == m_n
            _model_scatter(model_swa, model_table, start_arg, keys_arg)
            return hidden_in, carried_pre_in, None

        def _fake_l1_forward(
            _self_layer: object,
            hidden_in: torch.Tensor,
            carried_pre_in: torch.Tensor,
            *_a: object,
            **_kw: object,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            return hidden_in, carried_pre_in, None

        orig_fwd_layer = model_mod.DeepseekV41DecoderLayer._forward_layer

        def _dispatch_fwd_layer(self_layer: object, *args: object, **kwargs: object):
            if getattr(self_layer, "layer_id", -1) == 0:
                return _fake_l0_forward(self_layer, *args, **kwargs)
            if getattr(self_layer, "layer_id", -1) == 1:
                return _fake_l1_forward(self_layer, *args, **kwargs)
            return orig_fwd_layer(self_layer, *args, **kwargs)

        monkeypatch.setattr(model_mod.DeepseekV41DecoderLayer, "_forward_layer", _dispatch_fwd_layer)
        # Force partitioned prefill entry on CPU test by monkeypatching min_part_rows condition via layer0 moe
        m.layers[0].moe._has_ragged_backend = lambda *_a: True
        m.layers[0].moe._prefill_bf16_reduce = True

        step_m = DeepseekV41AttentionStep(
            caches=(
                Dsv41LayerCache(model_swa, None, None, None),
                Dsv41LayerCache(torch.zeros_like(model_swa), None, None, None),
            ),
            swa_table=model_table,
            compressed_tables={1: model_table},
            query_lengths=(m_n,),
            context_lengths=(m_ctx,),
            is_spec_verify=False,
            cache_only_prefill=cache_only,
        )
        # Ensure shard is entered on CPU model by passing shard-compatible state directly via monkeypatched condition
        # Wait: DeepseekV41Model.forward sets shard only when _partition_end > 0 and input_ids.numel() > min_part_rows.
        # Since window_size == 4 and _replay_layer == _partition_end == 1 and _has_ragged_backend is True,
        # min_part_rows == window_size == 4 < m_n (19), so sharded prefill + can_ced_tail_source activate directly!
        rope_m = (torch.zeros((m_ctx, 2)), torch.zeros((m_ctx, 2)))
        with torch.no_grad(), set_forward_context(ForwardContext({DeepseekV41AttentionStep: step_m})):
            m(full_ids, full_pos, rope_m, None, -1)

        assert scatter_records == [(m_start, m_n)], f"cache_only={cache_only}: got {scatter_records}"
        for pos in range(m_start, m_ctx):
            slot_val = model_swa[pos // m_block, pos % m_block, 0]
            assert not torch.equal(slot_val, torch.full_like(slot_val, -1024.0)), (
                f"cache_only={cache_only}: unwritten SWA slot at pos={pos}"
            )
            torch.testing.assert_close(slot_val, expected_all_keys[pos - m_start])
