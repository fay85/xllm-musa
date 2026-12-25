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

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
    DeepseekV41AttentionStep,
    Dsv41LayerCache,
)
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_tree import Dsv41TreeVerify
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_verify import Dsv41VerifyCacheJournal
from xllm.python_v2.platforms.musa.models import deepseek_v41_engram as engram
from xllm.python_v2.platforms.musa.ops.distributed import communication


@pytest.fixture
def checkpoint(tmp_path: Path) -> tuple[SimpleNamespace, Path, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    safe_torch = pytest.importorskip("safetensors.torch")
    cfg = SimpleNamespace(
        engram_layer_ids=(1, 14),
        engram_num_embeddings=(64, 64),
        engram_max_ngram_size=4,
        engram_head_dim=32,
        engram_n_heads=8,
        engram_pad_token_id=2,
        engram_compressed_vocab_size=4,
        tp_rank=2,
        tp_size=8,
        hidden_size=4,
        hc_mult=4,
        vocab_size=8,
    )
    path = tmp_path / "engram_hash_state.native"
    values = {
        "layer_ids": torch.tensor([1, 14]),
        "token_map": torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]),
        "multipliers": torch.tensor([[1, 3, 5, 7], [11, 13, 17, 19]]),
        "primes": torch.full((2, 3, 8), 2, dtype=torch.int64),
        "offsets": 2 * torch.arange(24).repeat(2, 1),
    }
    safe_torch.save_file(values, path)
    shard = {}
    for layer in (1, 14):
        prefix = f"layers.{layer}.engram."
        # Row 13 from this rank's first head carries -1 × 2 in its first
        # element. Include a scale of 0 to exercise the subnormal exponent.
        table = torch.zeros(64, 32, dtype=torch.uint8)
        table[13, :2] = torch.tensor([184, 56], dtype=torch.uint8)
        scale = torch.full((64, 1), 127, dtype=torch.uint8)
        scale[13] = 128
        table[12, 0] = 56
        scale[12] = 0
        projection = torch.zeros(20, 768, dtype=torch.uint8)
        projection[:, 192] = 56
        shard[prefix + "embed.weight"] = table
        shard[prefix + "embed.scale"] = scale
        shard[prefix + "wkv.weight"] = projection
        shard[prefix + "wkv.scale"] = torch.full((1, 24), 127, dtype=torch.uint8)
        shard[prefix + "q_weight"] = torch.ones(4, 4, dtype=torch.bfloat16)
        shard[prefix + "k_weight"] = torch.ones(4, 4, dtype=torch.bfloat16)
    return cfg, path, values, shard


def test_engram_verify_projects_local_columns_before_reduction(
    checkpoint: tuple[SimpleNamespace, Path, dict[str, torch.Tensor], dict[str, torch.Tensor]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, path, _, shard = checkpoint
    model = engram.DeepseekV41Engram(cfg, sidecar_path=path, device=torch.device("cpu"))
    model._shard_limit = 24
    shard["layers.1.engram.wkv.scale"][0, 6] = 128
    model.load_weights([shard])
    shard["layers.1.engram.wkv.weight"].zero_()
    hashes = torch.tensor([[[13, 14, 16], [12, 14, 16]]], dtype=torch.int32)
    step = engram.DeepseekV41EngramStep(hashes, torch.tensor([True]), is_spec_verify=True)

    def project(local: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        assert local.shape == (1, 96) and weight.shape == (20, 96)
        assert weight.is_contiguous() and scale.is_contiguous()
        assert weight[:, 0].eq(56).all() and scale.tolist() == [[2.0, 1.0, 1.0]]
        return local[:, :1].expand(1, 20).clone()

    monkeypatch.setattr(engram.ops, "deepseek_v41_engram_projection", project, raising=False)
    monkeypatch.setattr(communication, "tp_all_reduce", lambda value: value.add_(3))
    monkeypatch.setattr(engram.ops, "deepseek_v41_engram_gate", lambda _, kv, *args: kv)
    actual = model.inject(1, torch.zeros((1, 4, 4), dtype=torch.bfloat16), step)
    torch.testing.assert_close(actual, torch.ones((1, 20), dtype=torch.bfloat16))


def test_engram_cpu_table_ownership_and_projection(
    checkpoint: tuple[SimpleNamespace, Path, dict[str, torch.Tensor], dict[str, torch.Tensor]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, path, _, shard = checkpoint
    model = engram.DeepseekV41Engram(cfg, sidecar_path=path, device=torch.device("cpu"))
    model.load_weights([shard])
    # The caller can release its checkpoint mmap after loading.
    shard["layers.1.engram.embed.weight"].zero_()
    assert model._tables[0].rows.shape == (6, 32)
    hashes = torch.tensor([[[13, 14, 16], [12, 14, 16]], [[13, 14, 16], [12, 14, 16]]], dtype=torch.int32)
    subnormal = model._tables[1].gather(hashes[:1, 1, :])[0, 0]
    assert float(subnormal) == 2.0**-127
    active = torch.tensor([True, False])
    step = engram.DeepseekV41EngramStep(hashes, active)

    def gather(local: torch.Tensor, *, dim: int, world_size: int) -> torch.Tensor:
        assert (dim, world_size) == (1, 8)
        assert local.dtype == torch.bfloat16
        torch.testing.assert_close(local[:, :2], torch.tensor([[-2, 2], [-2, 2]], dtype=torch.bfloat16))
        return torch.cat((local.new_zeros(2, 192), local, local.new_zeros(2, 480)), dim=1)

    def gate(
        hidden: torch.Tensor, kv: torch.Tensor, query: torch.Tensor, key: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        assert query.dtype == key.dtype == hidden.dtype
        assert mask.tolist() == [True, False]
        torch.testing.assert_close(kv, torch.full((2, 20), -2, dtype=torch.bfloat16))
        return hidden + kv[:, :4].unsqueeze(1) * mask[:, None, None]

    monkeypatch.setattr(engram, "tp_all_gather", gather)
    monkeypatch.setattr(engram.ops, "deepseek_v41_block32_qdq", lambda activation: (activation,))
    monkeypatch.setattr(engram.ops, "deepseek_v41_engram_gate", gate)
    hidden = torch.ones(2, 4, 4, dtype=torch.bfloat16)
    actual = model.inject(1, hidden, step)
    torch.testing.assert_close(actual, torch.stack((-hidden[0], hidden[1])))


def test_engram_local_rows_preserve_head_order_and_mask_padding(
    checkpoint: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, path, _, shard = checkpoint
    model = engram.DeepseekV41Engram(cfg, sidecar_path=path, device=torch.device("cpu"))
    model.load_weights([shard])
    hashes = torch.tensor([[[13, 14, 16], [12, 14, 16]]], dtype=torch.int32).repeat(19, 1, 1)
    mask = torch.zeros(19, dtype=torch.bool)
    mask[6:9] = torch.tensor([True, False, True])
    step = engram.DeepseekV41EngramStep(hashes, mask)

    def exchange(output: torch.Tensor, values: torch.Tensor, *, group: object) -> None:
        assert values.shape == (8, 3, 96)
        assert values.flatten(0, 1)[19:].count_nonzero() == 0
        output.zero_()
        output[2].copy_(values[2])

    def gate(
        hidden: torch.Tensor, kv: torch.Tensor, query: torch.Tensor, key: torch.Tensor, active: torch.Tensor
    ) -> torch.Tensor:
        torch.testing.assert_close(kv, torch.full((3, 20), -2, dtype=torch.bfloat16))
        return hidden + kv[:, :4].unsqueeze(1) * active[:, None, None]

    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
    monkeypatch.setattr(communication, "tp_group", lambda device: None)
    monkeypatch.setattr(engram.ops, "deepseek_v41_block32_qdq", lambda activation: (activation,))
    monkeypatch.setattr(engram.ops, "deepseek_v41_engram_gate", gate)
    hidden = torch.ones(3, 4, 4, dtype=torch.bfloat16)
    actual = model.inject_partitioned(1, hidden, step)
    torch.testing.assert_close(actual, torch.stack((-hidden[0], hidden[1], -hidden[2])))


def test_engram_packed_step_scopes_restore_and_lookback_per_request(
    checkpoint: tuple[SimpleNamespace, Path, dict[str, torch.Tensor], dict[str, torch.Tensor]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, path, _, shard = checkpoint
    model = engram.DeepseekV41Engram(cfg, sidecar_path=path, device=torch.device("cpu"))
    model.load_weights([shard])
    swa = torch.zeros(2, 4, 16, dtype=torch.bfloat16)
    attention_step = DeepseekV41AttentionStep(
        caches=(Dsv41LayerCache(swa),),
        swa_table=torch.tensor([[0], [1]], dtype=torch.int32),
        compressed_tables={},
        query_lengths=(1, 2),
        context_lengths=(4, 6),
        engram_lookback_token_ids=torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32),
        engram_lookback_positions=torch.tensor([3, 2], dtype=torch.int32),
        engram_history=(2, 7, 7, 129264),
    )
    seen = []

    def hash_op(
        ids: torch.Tensor,
        positions: torch.Tensor,
        table: torch.Tensor,
        history: torch.Tensor,
        token_map: torch.Tensor,
        multipliers: torch.Tensor,
        primes: torch.Tensor,
        offsets: torch.Tensor,
        pad: int,
        block: int,
        start: int,
        lookback: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seen.append((ids.tolist(), positions.tolist(), table.tolist(), start, lookback.tolist()))
        assert history[[2, 7]].tolist() == [3, -1]
        assert pad == 2 and block == 4
        return offsets.unsqueeze(0).expand(ids.numel(), -1, -1).to(torch.int32), ids.ne(129264)

    monkeypatch.setattr(engram.ops, "deepseek_v41_paged_engram_hash_native", hash_op)
    step = model.prepare(torch.tensor([1, 129264, 2]), torch.tensor([3, 4, 5]), attention_step)
    assert seen == [([1], [3], [[0]], 3, [[1, 2, 3]]), ([129264, 2], [4, 5], [[1]], 4, [[-1, -1, -1]])]
    assert step.active.tolist() == [True, False, True]
    assert step.hashes.tolist() == [[[12, 14, 16], [12, 14, 16]]] * 3


def test_engram_rejects_sidecar_with_wrong_offsets(
    checkpoint: tuple[SimpleNamespace, Path, dict[str, torch.Tensor], dict[str, torch.Tensor]],
) -> None:
    cfg, path, assets, _ = checkpoint
    safe_torch = pytest.importorskip("safetensors.torch")
    assets["offsets"][1, 3] += 1
    safe_torch.save_file(assets, path)
    with pytest.raises(ValueError, match="invalid table bucket offsets"):
        engram.DeepseekV41Engram(cfg, sidecar_path=path, device=torch.device("cpu"))


def test_engram_verify_commits_only_the_accepted_history_rows(
    checkpoint: tuple[SimpleNamespace, Path, dict[str, torch.Tensor], dict[str, torch.Tensor]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, path, _, shard = checkpoint
    model = engram.DeepseekV41Engram(cfg, sidecar_path=path, device=torch.device("cpu"))
    model.load_weights([shard])
    swa = torch.zeros(1, 8, 16, dtype=torch.bfloat16)
    verify = Dsv41VerifyCacheJournal(("linear",), (3,))
    step = DeepseekV41AttentionStep(
        caches=(Dsv41LayerCache(swa),),
        swa_table=torch.tensor([[0]], dtype=torch.int32),
        compressed_tables={},
        query_lengths=(3,),
        context_lengths=(10,),
        engram_history=(6, 3),
        is_spec_verify=True,
        verify=verify,
    )

    def hash_op(
        ids: torch.Tensor,
        positions: torch.Tensor,
        table: torch.Tensor,
        history: torch.Tensor,
        token_map: torch.Tensor,
        multipliers: torch.Tensor,
        primes: torch.Tensor,
        offsets: torch.Tensor,
        pad: int,
        block: int,
        start: int,
        lookback: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert history.tolist() == [0, 0, 0, 0, 0, 0, 3, 0]
        history.index_copy_(0, positions.remainder(block), ids.to(torch.int32))
        return offsets.unsqueeze(0).expand(ids.numel(), -1, -1).to(torch.int32), ids.ne(0)

    monkeypatch.setattr(engram.ops, "deepseek_v41_paged_engram_hash_native", hash_op)
    model.prepare(torch.tensor([1, 2, 3]), torch.tensor([7, 8, 9]), step)
    assert model._history.tolist() == [0, 0, 0, 0, 0, 0, 3, 0]
    verify.commit(verify.accepted_lengths(("linear",), torch.tensor([[2, 90, -1]])))
    assert model._history.tolist() == [2, 0, 0, 0, 0, 0, 3, 1]


def test_engram_tree_hash_isolates_the_side_predecessors_and_commits_the_winner(
    checkpoint: tuple[SimpleNamespace, Path, dict[str, torch.Tensor], dict[str, torch.Tensor]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, path, _, shard = checkpoint
    model = engram.DeepseekV41Engram(cfg, sidecar_path=path, device=torch.device("cpu"))
    model.load_weights([shard])
    swa = torch.zeros(1, 8, 16, dtype=torch.bfloat16)
    positions = torch.tensor([6, 7, 8, 9, 7, 8])
    tree = Dsv41TreeVerify(("fork",), positions, (6,), (6,))
    attention_step = DeepseekV41AttentionStep(
        caches=(Dsv41LayerCache(swa),),
        swa_table=torch.tensor([[0]], dtype=torch.int32),
        compressed_tables={},
        query_lengths=(6,),
        context_lengths=(12,),
        engram_history=(5, 3),
        is_spec_verify=True,
        tree=tree,
    )
    seen = []

    def hash_op(
        ids: torch.Tensor,
        pos: torch.Tensor,
        table: torch.Tensor,
        history: torch.Tensor,
        token_map: torch.Tensor,
        multipliers: torch.Tensor,
        primes: torch.Tensor,
        offsets: torch.Tensor,
        pad: int,
        block: int,
        start: int,
        lookback: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seen.append(tuple(ids.tolist()))
        assert history.tolist() == [0, 0, 0, 0, 0, 3, 0, 0]
        predecessors = torch.cat((history[5:6], ids[:-1]))
        history.index_copy_(0, pos.remainder(block), ids.to(torch.int32))
        return predecessors[:, None, None].expand(-1, *offsets.shape).to(torch.int32), ids.ne(0)

    monkeypatch.setattr(engram.ops, "deepseek_v41_paged_engram_hash_native", hash_op)
    step = model.prepare(torch.tensor([1, 2, 3, 4, 5, 6]), positions, attention_step)
    assert seen == [(1, 2, 3, 4), (1, 5, 6)]
    assert step.hashes[:, 0, 0].tolist() == [3, 1, 2, 3, 1, 5]
    assert model._history.tolist() == [0, 0, 0, 0, 0, 3, 0, 0]
    tree.finish(("fork",), torch.tensor([[5, 7, -1, -1, -1, -1]]), torch.tensor([2]))
    assert model._history.tolist() == [0, 0, 0, 0, 0, 3, 1, 5]


def test_engram_q6_commits_only_each_requests_winning_prefix(
    checkpoint: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, path, _, shard = checkpoint
    model = engram.DeepseekV41Engram(cfg, sidecar_path=path, device=torch.device("cpu"))
    model.load_weights([shard])
    positions = torch.tensor([6, 7, 8, 9, 7, 8, 2, 3, 4, 5, 4, 5])
    requests = ("side", "main")
    tree = Dsv41TreeVerify(requests, positions, (6, 2), (6, 6))
    state = DeepseekV41AttentionStep(
        caches=(Dsv41LayerCache(torch.zeros(2, 8, 16, dtype=torch.bfloat16)),),
        swa_table=torch.tensor([[0], [1]], dtype=torch.int32),
        compressed_tables={},
        query_lengths=(6, 6),
        context_lengths=(12, 8),
        is_spec_verify=True,
        tree=tree,
    )
    history = torch.full((16,), -1, dtype=torch.int32)
    slots = torch.tensor([6, 7, 0, 1, 7, 0, 10, 11, 12, 13, 12, 13])
    mapped = torch.arange(12, dtype=torch.int32)

    def fake_refresh(*args: object) -> None:
        hashes, active, out_mapped, out_slots, out0, out1 = args[-6:]
        hashes.zero_()
        active.fill_(True)
        out_mapped.copy_(mapped)
        out_slots.copy_(slots)
        out0.zero_()
        out1.zero_()

    monkeypatch.setattr(engram.ops, "deepseek_v41_w6r_engram_tree_q6_refresh", fake_refresh)
    model._prepare_q6(torch.arange(12), positions, state, torch.empty(2, 0), history, 8)
    assert history.eq(-1).all()
    accepted = torch.tensor([[7, 8, -1, -1, -1, -1], [9, 10, 11, -1, -1, -1]])
    tree.finish(requests, accepted, torch.tensor([2, 0]))
    expected = torch.full_like(history, -1)
    expected[[6, 7, 10, 11, 12]] = mapped[[0, 4, 6, 7, 8]]
    assert torch.equal(history, expected)


def test_engram_async_state_takes_layers_and_cancels_unfinished(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, int, int]] = []

    def fake_finish(handle: int, layer_idx: int, out: torch.Tensor) -> None:
        calls.append(("finish", handle, layer_idx))
        out.fill_(float(layer_idx + 1))

    def fake_cancel(handle: int) -> None:
        calls.append(("cancel", handle, -1))

    monkeypatch.setattr(engram.ops, "deepseek_v41_engram_cpu_lut_gather_layer_finish", fake_finish, raising=False)
    monkeypatch.setattr(engram.ops, "deepseek_v41_engram_cpu_lut_gather_cancel", fake_cancel, raising=False)

    state = engram._AsyncEngramState(handle=7, rows=4, local_cols=8, device=torch.device("cpu"))
    out0 = state.take(0)
    out1 = state.take(1)
    state.cancel()
    assert torch.equal(out0, torch.ones((4, 8), dtype=torch.bfloat16))
    assert torch.equal(out1, torch.full((4, 8), 2.0, dtype=torch.bfloat16))
    assert calls == [("finish", 7, 0), ("finish", 7, 1)]

    aborted = engram._AsyncEngramState(handle=9, rows=4, local_cols=8, device=torch.device("cpu"))
    aborted.take(0)
    aborted.cancel()
    aborted.cancel()
    assert calls[-2:] == [("finish", 9, 0), ("cancel", 9, -1)]


def test_engram_pre_gathered_skips_host_table_gather(
    checkpoint: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, path, _, shard = checkpoint
    model = engram.DeepseekV41Engram(cfg, sidecar_path=path, device=torch.device("cpu"))
    model.load_weights([shard])
    hashes = torch.tensor([[[13, 14, 16], [12, 14, 16]], [[14, 15, 16], [13, 14, 15]]], dtype=torch.int32)
    active = torch.ones((2,), dtype=torch.bool)
    hidden = torch.zeros((2, cfg.hc_mult, cfg.hidden_size), dtype=torch.bfloat16)
    monkeypatch.setattr(engram, "tp_all_gather", lambda val, *, dim, world_size: val.repeat(1, world_size))
    monkeypatch.setattr(engram.ops, "deepseek_v41_block32_qdq", lambda val: (val,))
    monkeypatch.setattr(engram.ops, "deepseek_v41_engram_gate", lambda h, kv, *args: kv)
    pre0 = model._tables[0].gather(hashes.select(1, 0))
    pre1 = model._tables[1].gather(hashes.select(1, 1))
    ref_step = engram.DeepseekV41EngramStep(hashes=hashes, active=active)
    expected = model.inject(cfg.engram_layer_ids[0], hidden, ref_step)

    def fail_gather(_self: object, _h: torch.Tensor) -> torch.Tensor:
        raise AssertionError("_HostTable.gather must not be called when step.gathered is set")

    monkeypatch.setattr(engram._HostTable, "gather", fail_gather)
    fast_step = engram.DeepseekV41EngramStep(hashes=hashes, active=active, gathered=(pre0, pre1))
    actual = model.inject(cfg.engram_layer_ids[0], hidden, fast_step)
    torch.testing.assert_close(actual, expected)


def test_engram_q6_unified_batched_commit_updates_history_for_winning_branch(
    checkpoint: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllm.python_v2.platforms.musa.deepseek_v41_verify_replay import UnifiedGraphCommitState

    cfg, path, _, shard = checkpoint
    model = engram.DeepseekV41Engram(cfg, sidecar_path=path, device=torch.device("cpu"))
    model.load_weights([shard])
    positions = torch.tensor([6, 7, 8, 9, 7, 8, 2, 3, 4, 5, 4, 5])
    requests = ("side", "main")
    tree = Dsv41TreeVerify(requests, positions, (6, 2), (6, 6))
    state = DeepseekV41AttentionStep(
        caches=(Dsv41LayerCache(torch.zeros(2, 8, 16, dtype=torch.bfloat16)),),
        swa_table=torch.tensor([[0], [1]], dtype=torch.int32),
        compressed_tables={},
        query_lengths=(6, 6),
        context_lengths=(12, 8),
        is_spec_verify=True,
        tree=tree,
    )
    history = torch.full((16,), -1, dtype=torch.int32)
    slots = torch.tensor([6, 7, 0, 1, 7, 0, 10, 11, 12, 13, 12, 13])
    mapped = torch.arange(12, dtype=torch.int32)

    def fake_refresh(*args: object) -> None:
        hashes, active, out_mapped, out_slots, out0, out1 = args[-6:]
        hashes.zero_()
        active.fill_(True)
        out_mapped.copy_(mapped)
        out_slots.copy_(slots)
        out0.zero_()
        out1.zero_()

    monkeypatch.setattr(engram.ops, "deepseek_v41_w6r_engram_tree_q6_refresh", fake_refresh)
    step = model._prepare_q6(
        torch.arange(12),
        positions,
        state,
        torch.empty(2, 0),
        history,
        8,
        stage_in_journal=False,
    )
    assert step.staged_history is not None
    assert not tree.journal._pending
    assert history.eq(-1).all()

    pending_commit = UnifiedGraphCommitState((), (), state, staged_engram=step.staged_history)
    accepted = torch.tensor([[7, 8, -1, -1, -1, -1], [9, 10, 11, -1, -1, -1]])
    pending_commit.finish(requests, accepted, torch.tensor([2, 0]))
    expected = torch.full_like(history, -1)
    expected[[6, 7, 10, 11, 12]] = mapped[[0, 4, 6, 7, 8]]
    assert torch.equal(history, expected)
