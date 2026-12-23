# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""JoyOV2 USP memberships, ring Laser LSE merge, and text-encoder sync."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist

import xllm.python.distributed as distributed

distributed.__path__ = [str(Path(__file__).parents[2] / "xllm/python/distributed")]
collectives = importlib.import_module("xllm.python.distributed.collectives")
distributed.collectives = collectives

from xllm.python.models.dit.transformers import joyo_usp as joyo_usp_mod
from xllm.python.models.dit.transformers.joyo_usp import (
    USP_R_GROUP,
    _tensor_from_bytes,
    _tensor_to_bytes,
    all_gather_with_fixed_pad,
    cross_host_te_role,
    is_cross_host_usp,
    is_ulysses_mode,
    is_usp_mode,
    launch_ring_kv_gather,
    lse_to_ring_stats,
    merge_attn_lse,
    merge_attn_lse_blocks,
    merge_attn_lse_blocks_eager,
    packed_attn_lse,
    packed_window_counts,
    parse_named_sp_mode,
    parse_usp_mode,
    ring_merge_library_paths,
    run_usp_ring_laser,
    sync_cross_host_prompt_embeds,
    usp_memberships,
    usp_ring_p2p_enabled,
)
from xllm.python.models.dit.transformers.joyo_v2 import JoyOV2Attention


class _MemStore:
    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}

    def set(self, key: str, value: bytes | str) -> None:
        self.data[key] = value if isinstance(value, bytes) else value.encode("utf-8")

    def get(self, key: str) -> bytes:
        return self.data[key]

    def wait(self, keys: list[str]) -> None:
        missing = [key for key in keys if key not in self.data]
        if missing:
            raise KeyError(missing)

    def add(self, key: str, value: int) -> int:
        current = int(self.data.get(key, b"0").decode("ascii")) + value
        self.data[key] = str(current).encode("ascii")
        return current

    def delete_key(self, key: str) -> bool:
        return self.data.pop(key, None) is not None


def test_usp_memberships_are_host_contiguous_for_width_16() -> None:
    u_groups, r_groups = usp_memberships(range(32), 16, 2)

    assert u_groups == [list(range(16)), list(range(16, 32))]
    assert r_groups[0] == [0, 16]
    assert r_groups[15] == [15, 31]
    assert len(r_groups) == 16


def test_usp_memberships_are_host_contiguous_for_ring_3() -> None:
    u_groups, r_groups = usp_memberships(range(48), 16, 3)

    assert u_groups == [list(range(16)), list(range(16, 32)), list(range(32, 48))]
    assert r_groups[0] == [0, 16, 32]
    assert r_groups[15] == [15, 31, 47]
    assert len(r_groups) == 16


def test_usp_memberships_reject_wrong_rank_count_for_width_16() -> None:
    with pytest.raises(ValueError, match="32 SP ranks"):
        usp_memberships(range(16), 16, 2)


def test_usp_memberships_are_host_contiguous_for_width_8() -> None:
    u_groups, r_groups = usp_memberships(range(16), 8, 2)

    assert u_groups == [list(range(8)), list(range(8, 16))]
    assert r_groups[0] == [0, 8]
    assert r_groups[7] == [7, 15]
    assert len(r_groups) == 8


def test_usp_memberships_reject_wrong_rank_count_for_width_8() -> None:
    with pytest.raises(ValueError, match="16 SP ranks"):
        usp_memberships(range(32), 8, 2)


def test_usp_memberships_follow_parsed_width_and_ring() -> None:
    topology = parse_usp_mode("ulysses4ring2")
    assert topology is not None
    u_groups, r_groups = usp_memberships(range(topology.sp_size), topology.u_size, topology.r_size)
    assert u_groups == [list(range(4)), list(range(4, 8))]
    assert r_groups[0] == [0, 4]
    assert r_groups[3] == [3, 7]


def test_usp_overlap_keeps_ring_laser_path() -> None:
    assert hasattr(JoyOV2Attention, "_reshard_usp_overlap")
    assert hasattr(JoyOV2Attention, "_run_usp_ring_laser")
    assert callable(launch_ring_kv_gather)
    assert callable(packed_attn_lse)
    assert callable(run_usp_ring_laser)
    assert "ring_attention" not in JoyOV2Attention._run_attention.__name__


def test_packed_window_counts_keep_zero_samples() -> None:
    assert packed_window_counts((10, 20), 0, 16) == (10, 6)
    assert packed_window_counts((10, 20), 16, 32) == (0, 14)
    assert packed_window_counts((124000, 440), 0, 62224) == (62224, 0)
    assert packed_window_counts((124000, 440), 62224, 124448) == (61776, 440)


def test_ring_kv_planes_are_dense_views_after_gather() -> None:
    blocks = torch.arange(3 * 5 * 2 * 8).view(3, 5, 2, 8)
    packed = [joyo_usp_mod.pack_ring_kv(*block.chunk(2, dim=-1)) for block in blocks.split(1)]
    gathered = torch.cat(packed, dim=1)
    for peer, block in enumerate(gathered.split(5, dim=1)):
        k, v = joyo_usp_mod.ring_kv_views(block)
        assert k.is_contiguous() and v.is_contiguous()
        assert k.data_ptr() == block.data_ptr()
        assert v.data_ptr() == block.data_ptr() + k.numel() * k.element_size()
        torch.testing.assert_close(torch.cat((k, v), dim=-1), blocks[peer : peer + 1])


def test_merge_attn_lse_prefers_finite_side() -> None:
    out_a = torch.ones(2, 3, 4)
    out_b = torch.full((2, 3, 4), 5.0)
    lse_a = torch.zeros(2, 3)
    lse_b = torch.full((2, 3), float("-inf"))
    merged = merge_attn_lse(out_a, lse_a, out_b, lse_b)
    assert torch.allclose(merged, out_a)


def test_merge_attn_lse_blocks_matches_pairwise_for_three_shards() -> None:
    torch.manual_seed(0)
    outs = [torch.randn(5, 2, 4) for _ in range(3)]
    lses = [torch.randn(5, 2) for _ in range(3)]
    pairwise = outs[0]
    pairwise_lse = lses[0]
    for out, lse in zip(outs[1:], lses[1:], strict=True):
        pairwise, pairwise_lse = joyo_usp_mod.merge_attn_lse_with_lse(pairwise, pairwise_lse, out, lse)
    merged = merge_attn_lse_blocks_eager(outs, lses)
    torch.testing.assert_close(merged, pairwise, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(merge_attn_lse_blocks(outs, lses), merged)
    torch.testing.assert_close(merge_attn_lse_blocks(torch.stack(outs), torch.stack(lses)), merged)


def test_merge_attn_lse_blocks_keeps_empty_rows_at_zero() -> None:
    outs = [torch.ones(2, 1, 4), torch.full((2, 1, 4), 7.0)]
    lses = [torch.tensor([[0.0], [float("-inf")]]), torch.tensor([[float("-inf")], [float("-inf")]])]
    merged = merge_attn_lse_blocks_eager(outs, lses)
    torch.testing.assert_close(merged[0], outs[0][0])
    assert torch.count_nonzero(merged[1]) == 0


def test_lse_to_ring_stats_weighs_finite_rows_alone() -> None:
    lse = torch.tensor([[0.5, float("-inf")], [float("nan"), 1.25]])
    row_max, row_sum = lse_to_ring_stats(lse)
    assert row_max[0, 0].item() == pytest.approx(0.5)
    assert row_sum[0, 0].item() == 1.0
    assert row_max[1, 1].item() == pytest.approx(1.25)
    assert torch.isneginf(row_max[0, 1]) and row_sum[0, 1].item() == 0.0
    assert torch.isneginf(row_max[1, 0]) and row_sum[1, 0].item() == 0.0


def test_ring_merge_library_paths_search_cann_vendors_after_custom_opp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    custom = tmp_path / "laser"
    cann = tmp_path / "opp"
    vendor = cann / "vendors" / "custom_xllm_math"
    custom.mkdir()
    vendor.mkdir(parents=True)
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", str(custom))
    monkeypatch.setenv("ASCEND_OPP_PATH", str(cann))
    monkeypatch.delenv("JOYO_RING_MERGE_OPP", raising=False)
    paths = ring_merge_library_paths()
    assert paths[0] == str(custom / "op_api" / "lib" / "libcust_opapi.so")
    assert str(vendor / "op_api" / "lib" / "libcust_opapi.so") in paths


def test_usp_ring_p2p_is_for_rings_wider_than_two(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XLLM_JOYO_USP_RING_P2P", raising=False)
    assert not usp_ring_p2p_enabled(2)
    assert usp_ring_p2p_enabled(3)
    monkeypatch.setenv("XLLM_JOYO_USP_RING_P2P", "0")
    assert not usp_ring_p2p_enabled(3)


@pytest.mark.parametrize("r_size", [3, 4, 5, 16])
def test_ring_p2p_exchange_ping_pongs_its_receive_buffers(monkeypatch: pytest.MonkeyPatch, r_size: int) -> None:
    """Hop ``s`` lands in ``recv_bufs[s % 2]`` and is forwarded from there at step ``s + 1``."""
    landed: list[torch.Tensor] = []

    def irecv(tensor: torch.Tensor, src: int, group_name: str) -> MagicMock:
        landed.append(tensor)
        return MagicMock()

    monkeypatch.setattr(collectives, "named_group_rank", lambda name, device: 0)
    monkeypatch.setattr(collectives, "named_group_size", lambda name, device: r_size)
    monkeypatch.setattr(collectives, "isend", lambda tensor, dst, group_name: MagicMock())
    monkeypatch.setattr(collectives, "irecv", irecv)
    monkeypatch.setattr(joyo_usp_mod, "_open_ring_links", lambda device: None)
    monkeypatch.setattr(joyo_usp_mod, "ring_send_stream", lambda device: MagicMock())
    monkeypatch.setattr(joyo_usp_mod, "ring_side_stream", lambda device: MagicMock())
    monkeypatch.setattr(torch, "npu", MagicMock(), raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)

    exchange = joyo_usp_mod.RingP2PExchange(torch.zeros(1, 8, 1, 4))
    assert exchange.size == r_size
    assert len(exchange.recv_bufs) == 2
    current = exchange.payload
    for step in range(r_size - 1):
        exchange.start(current)
        # The hop never lands in the buffer it forwards.
        assert landed[step] is not current
        assert landed[step] is exchange.recv_bufs[step % 2]
        current = exchange.wait()
        assert current is exchange.recv_bufs[step % 2]
    assert len(landed) == r_size - 1


def test_usp_modes_keep_their_public_names() -> None:
    assert is_usp_mode("ulysses8ring2")
    assert is_usp_mode("ulysses16ring2")
    assert is_usp_mode("ulysses16ring3")
    assert is_ulysses_mode("ulysses")
    assert is_ulysses_mode("ulysses16ring1")
    assert not is_usp_mode("ulysses")
    assert not is_usp_mode("ulysses16ring1")
    assert not is_usp_mode("kv_allgather")
    assert not is_usp_mode("u16r2")
    assert not is_usp_mode("u16r1")
    assert not is_ulysses_mode("u16r2")
    assert parse_named_sp_mode("ulysses16ring1").u_size == 16
    assert parse_named_sp_mode("ulysses16ring1").r_size == 1
    assert parse_usp_mode("ulysses16ring2").sp_size == 32
    assert parse_usp_mode("ulysses16ring3").r_size == 3
    assert parse_usp_mode("ulysses8ring2").u_size == 8
    assert parse_usp_mode("ulysses4ring2").sp_size == 8
    assert parse_usp_mode("ulysses8ring4").r_size == 4
    assert parse_usp_mode("ulysses16ring10").r_size == 10
    assert is_cross_host_usp("ulysses16ring2")
    assert is_cross_host_usp("ulysses16ring3")
    assert is_cross_host_usp("ulysses8ring4")
    assert not is_cross_host_usp("ulysses8ring2")
    assert not is_cross_host_usp("ulysses4ring2")
    assert not is_cross_host_usp("ulysses16ring1")


def test_cross_host_te_role_skips_single_host_modes() -> None:
    assert cross_host_te_role("kv_allgather", torch.device("cpu")) is None
    assert cross_host_te_role("ulysses", torch.device("cpu")) is None
    assert cross_host_te_role("ulysses16ring1", torch.device("cpu")) is None
    assert cross_host_te_role("ulysses8ring2", torch.device("cpu")) is None


def test_cross_host_te_role_owner_is_r_rank_0(monkeypatch: pytest.MonkeyPatch) -> None:
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    monkeypatch.setattr(collectives, "named_group", lambda name, device: group if name == USP_R_GROUP else None)
    monkeypatch.setattr(collectives, "named_group_rank", lambda name, device: 0)
    monkeypatch.setattr(collectives, "named_group_size", lambda name, device: 2)
    assert cross_host_te_role("ulysses16ring2", torch.device("cpu")) == "owner"
    monkeypatch.setattr(collectives, "named_group_size", lambda name, device: 3)
    assert cross_host_te_role("ulysses16ring3", torch.device("cpu")) == "owner"


def test_cross_host_te_role_replica_is_r_rank_1(monkeypatch: pytest.MonkeyPatch) -> None:
    group = SimpleNamespace(rank=lambda: 1, size=lambda: 2)
    monkeypatch.setattr(collectives, "named_group", lambda name, device: group if name == USP_R_GROUP else None)
    monkeypatch.setattr(collectives, "named_group_rank", lambda name, device: 1)
    monkeypatch.setattr(collectives, "named_group_size", lambda name, device: 2)
    assert cross_host_te_role("ulysses16ring2", torch.device("cpu")) == "replica"


def test_cross_host_te_role_requires_r_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collectives, "named_group", lambda name, device: None)
    with pytest.raises(RuntimeError, match="dit_usp_r"):
        cross_host_te_role("ulysses16ring2", torch.device("cpu"))


def test_tensor_store_payload_roundtrip_bfloat16() -> None:
    payload = torch.arange(12, dtype=torch.int32).reshape(3, 4).to(torch.bfloat16)
    restored = _tensor_from_bytes(_tensor_to_bytes(payload))
    assert restored.dtype == torch.bfloat16
    assert torch.equal(restored.float(), payload.float())


def test_sync_cross_host_prompt_embeds_store_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _MemStore()
    monkeypatch.setattr(joyo_usp_mod, "_default_store", lambda: store)
    monkeypatch.setattr(joyo_usp_mod, "_cross_host_te_tick", lambda: 1)
    monkeypatch.setattr(collectives, "named_group_ranks", lambda name, device: (0, 16))
    monkeypatch.setattr(collectives, "named_group_size", lambda name, device: 2)
    seqlens = torch.tensor([3, 5], dtype=torch.int32)
    payload = torch.arange(64, dtype=torch.float32).reshape(8, 8)

    monkeypatch.setattr(collectives, "named_group_rank", lambda name, device: 0)
    owner_embeds, owner_seqlens = sync_cross_host_prompt_embeds(payload, seqlens, torch.device("cpu"), torch.float32, 8)
    assert torch.equal(owner_embeds, payload)
    assert owner_seqlens.tolist() == [3, 5]

    monkeypatch.setattr(collectives, "named_group_rank", lambda name, device: 1)
    replica_embeds, replica_seqlens = sync_cross_host_prompt_embeds(
        None, torch.zeros(2, dtype=torch.int32), torch.device("cpu"), torch.float32, 8
    )
    assert replica_seqlens.tolist() == [3, 5]
    assert torch.equal(replica_embeds, payload)
    assert store.data == {}


def _sync_cross_host_prompt_round(
    monkeypatch: pytest.MonkeyPatch,
    store: _MemStore,
    ranks: tuple[int, ...],
    payload: torch.Tensor,
    seqlens: torch.Tensor,
) -> None:
    monkeypatch.setattr(collectives, "named_group_ranks", lambda name, device: ranks)
    monkeypatch.setattr(collectives, "named_group_size", lambda name, device: len(ranks))
    monkeypatch.setattr(collectives, "named_group_rank", lambda name, device: 0)
    owner_embeds, owner_seqlens = sync_cross_host_prompt_embeds(
        payload, seqlens, torch.device("cpu"), payload.dtype, payload.shape[1]
    )
    assert torch.equal(owner_embeds, payload)
    assert owner_seqlens.tolist() == seqlens.tolist()
    assert store.data

    for replica_rank in range(1, len(ranks)):
        monkeypatch.setattr(collectives, "named_group_rank", lambda name, device, rank=replica_rank: rank)
        replica_embeds, replica_seqlens = sync_cross_host_prompt_embeds(
            None,
            torch.zeros(seqlens.numel(), dtype=torch.int32),
            torch.device("cpu"),
            payload.dtype,
            payload.shape[1],
        )
        assert replica_seqlens.tolist() == seqlens.tolist()
        assert torch.equal(replica_embeds, payload)
        if replica_rank < len(ranks) - 1:
            assert store.data
    assert store.data == {}


@pytest.mark.parametrize("ranks", [(0, 16), (0, 16, 32)])
def test_sync_cross_host_prompt_embeds_retires_store_keys(
    monkeypatch: pytest.MonkeyPatch, ranks: tuple[int, ...]
) -> None:
    store = _MemStore()
    tick = {"n": 0}
    monkeypatch.setattr(joyo_usp_mod, "_default_store", lambda: store)
    monkeypatch.setattr(joyo_usp_mod, "_cross_host_te_tick", lambda: tick["n"])
    seqlens = torch.tensor([3, 5], dtype=torch.int32)
    payload = torch.arange(64, dtype=torch.float32).reshape(8, 8)

    for round_id in range(3):
        tick["n"] = round_id + 1
        _sync_cross_host_prompt_round(monkeypatch, store, ranks, payload + round_id, seqlens)
        assert store.data == {}


class _FakeGroup:
    def __init__(self, rank: int, size: int) -> None:
        self._rank = rank
        self._size = size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


def _pack_padded_gather(tensor: torch.Tensor, min_rows: int) -> torch.Tensor:
    elems = max(1, tensor.numel() // tensor.shape[0])
    header_rows = (
        1
        if elems * tensor.element_size() >= 4
        else (3 + elems * tensor.element_size()) // max(tensor.element_size(), 1)
    )
    header = tensor.new_zeros((header_rows, *tensor.shape[1:]))
    header.view(torch.uint8).reshape(-1)[:4].copy_(
        torch.tensor([tensor.shape[0]], dtype=torch.int32, device=tensor.device).view(torch.uint8)
    )
    pad = tensor.new_zeros((min_rows - tensor.shape[0], *tensor.shape[1:]))
    return torch.cat((header, tensor, pad), dim=0)


def test_usp_padded_all_gather_restores_unequal_local_lengths(monkeypatch: pytest.MonkeyPatch) -> None:
    group = _FakeGroup(0, 2)
    left = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    right = torch.arange(9, dtype=torch.float32).reshape(3, 3) + 10
    min_rows = 4

    def gather_rows(output: torch.Tensor, tensor: torch.Tensor, group: object) -> None:
        packed = _pack_padded_gather(left, min_rows)
        assert tensor.shape[0] == packed.shape[0]
        torch.testing.assert_close(tensor[1:3], left)
        output.copy_(torch.cat((tensor, _pack_padded_gather(right, min_rows)), dim=0))

    monkeypatch.setattr(dist, "all_gather_into_tensor", gather_rows)
    monkeypatch.setattr(dist, "all_gather", MagicMock(side_effect=AssertionError("dim0 must use into_tensor")))
    gathered = all_gather_with_fixed_pad(left, 0, 2, group, min_rows=min_rows)
    torch.testing.assert_close(gathered, torch.cat((left, right), dim=0))


def test_usp_padded_all_gather_keeps_bf16_unrepresentable_lengths(monkeypatch: pytest.MonkeyPatch) -> None:
    group = _FakeGroup(0, 2)
    local = 5185
    peer = 5185
    min_rows = 8192
    left = torch.arange(local, dtype=torch.bfloat16).unsqueeze(1)
    right = torch.arange(peer, dtype=torch.bfloat16).unsqueeze(1) + 10000

    def gather_rows(output: torch.Tensor, tensor: torch.Tensor, group: object) -> None:
        packed = _pack_padded_gather(left, min_rows)
        assert tensor.shape[0] == packed.shape[0]
        output.copy_(torch.cat((tensor, _pack_padded_gather(right, min_rows)), dim=0))

    monkeypatch.setattr(dist, "all_gather_into_tensor", gather_rows)
    monkeypatch.setattr(dist, "all_gather", MagicMock(side_effect=AssertionError("dim0 must use into_tensor")))
    gathered = all_gather_with_fixed_pad(left, 0, 2, group, min_rows=min_rows)
    assert gathered.shape[0] == local + peer
    torch.testing.assert_close(gathered[:local].float(), left.float())


@pytest.mark.parametrize(("u_size", "r_size"), [(16, 2), (16, 3)])
def test_sync_cross_host_prompt_embeds_writes_once_per_sp_cohort(
    monkeypatch: pytest.MonkeyPatch, u_size: int, r_size: int
) -> None:
    store = _MemStore()
    set_calls: list[str] = []
    orig_set = store.set

    def tracked_set(key: str, value: bytes | str) -> None:
        set_calls.append(key)
        orig_set(key, value)

    monkeypatch.setattr(store, "set", tracked_set)
    monkeypatch.setattr(joyo_usp_mod, "_default_store", lambda: store)
    monkeypatch.setattr(joyo_usp_mod, "_cross_host_te_tick", lambda: 7)

    sp_ranks = tuple(range(u_size * r_size))
    u_groups, r_groups = usp_memberships(sp_ranks, u_size, r_size)
    seqlens = torch.tensor([3, 5], dtype=torch.int32)
    payload = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    state = {"rank": 0}

    def fake_group(name: str, _device: torch.device) -> object | None:
        if name == joyo_usp_mod.USP_U_GROUP:
            return _FakeGroup(state["rank"] % u_size, u_size)
        if name == USP_R_GROUP:
            return _FakeGroup(state["rank"] // u_size, r_size)
        return None

    def fake_ranks(name: str, _device: torch.device) -> tuple[int, ...]:
        rank = state["rank"]
        if name == "dit_sp":
            return sp_ranks
        if name == joyo_usp_mod.USP_U_GROUP:
            return tuple(u_groups[rank // u_size])
        if name == USP_R_GROUP:
            return tuple(r_groups[rank % u_size])
        return ()

    def fake_size(name: str, _device: torch.device) -> int:
        if name == joyo_usp_mod.USP_U_GROUP:
            return u_size
        if name == USP_R_GROUP:
            return r_size
        return len(sp_ranks)

    def fake_rank(name: str, _device: torch.device) -> int:
        rank = state["rank"]
        if name == joyo_usp_mod.USP_U_GROUP:
            return rank % u_size
        if name == USP_R_GROUP:
            return rank // u_size
        return rank

    monkeypatch.setattr(collectives, "named_group", fake_group)
    monkeypatch.setattr(collectives, "named_group_ranks", fake_ranks)
    monkeypatch.setattr(collectives, "named_group_size", fake_size)
    monkeypatch.setattr(collectives, "named_group_rank", fake_rank)

    # All host-0 ranks return their local tensors without copy-back; only rank 0 writes.
    for host0_rank in range(u_size):
        state["rank"] = host0_rank
        if host0_rank > 0:
            monkeypatch.setattr(
                joyo_usp_mod,
                "_default_store",
                MagicMock(side_effect=AssertionError("non-leader host-0 rank must not touch TCPStore")),
            )
        else:
            monkeypatch.setattr(joyo_usp_mod, "_default_store", lambda: store)
        owner_embeds, owner_seqlens = sync_cross_host_prompt_embeds(
            payload, seqlens, torch.device("cpu"), torch.float32, 8
        )
        assert owner_embeds.data_ptr() == payload.data_ptr()
        assert owner_seqlens.data_ptr() == seqlens.data_ptr()

    assert len(set_calls) == 2
    assert set_calls == [
        f"xllm/joyo/usp/enc/sp-0-{u_size * r_size - 1}/7/seqlens",
        f"xllm/joyo/usp/enc/sp-0-{u_size * r_size - 1}/7/embeds",
    ]

    # Remote replicas read the single shared key; only the last replica retires it.
    monkeypatch.setattr(joyo_usp_mod, "_default_store", lambda: store)
    replicas = range(u_size, u_size * r_size)
    for idx, replica_rank in enumerate(replicas):
        state["rank"] = replica_rank
        replica_embeds, replica_seqlens = sync_cross_host_prompt_embeds(
            None, torch.zeros(2, dtype=torch.int32), torch.device("cpu"), torch.float32, 8
        )
        assert torch.equal(replica_embeds, payload)
        assert replica_seqlens.tolist() == [3, 5]
        if idx < u_size * (r_size - 1) - 1:
            assert store.data
    assert store.data == {}


def test_sync_cross_host_prompt_embeds_isolates_cfg_cohorts(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _MemStore()
    monkeypatch.setattr(joyo_usp_mod, "_default_store", lambda: store)
    monkeypatch.setattr(joyo_usp_mod, "_cross_host_te_tick", lambda: 1)

    u_size, r_size = 4, 2
    cohorts = [
        (tuple(range(0, 8)), torch.tensor([2], dtype=torch.int32), torch.ones(2, 4)),
        (tuple(range(8, 16)), torch.tensor([3], dtype=torch.int32), torch.full((3, 4), 2.0)),
    ]
    state: dict[str, object] = {}

    monkeypatch.setattr(
        collectives,
        "named_group",
        lambda name, _d: _FakeGroup(0, u_size) if name == joyo_usp_mod.USP_U_GROUP else _FakeGroup(0, r_size),
    )
    monkeypatch.setattr(
        collectives,
        "named_group_ranks",
        lambda name, _d: state["sp"] if name == "dit_sp" else state["r_ranks"],
    )
    monkeypatch.setattr(
        collectives,
        "named_group_size",
        lambda name, _d: u_size if name == joyo_usp_mod.USP_U_GROUP else r_size,
    )
    monkeypatch.setattr(
        collectives,
        "named_group_rank",
        lambda name, _d: state["u_rank"] if name == joyo_usp_mod.USP_U_GROUP else state["r_rank"],
    )

    # Publish both cohorts before either cohort reads.
    for sp_ranks, seqlens, payload in cohorts:
        state.update(sp=sp_ranks, r_ranks=(sp_ranks[0], sp_ranks[u_size]), u_rank=0, r_rank=0)
        sync_cross_host_prompt_embeds(payload, seqlens, torch.device("cpu"), torch.float32, 4)

    for sp_ranks, seqlens, payload in cohorts:
        for u_rank in range(u_size):
            state.update(sp=sp_ranks, r_ranks=(sp_ranks[u_rank], sp_ranks[u_size + u_rank]), u_rank=u_rank, r_rank=1)
            embeds, got_lens = sync_cross_host_prompt_embeds(
                None, torch.zeros(1, dtype=torch.int32), torch.device("cpu"), torch.float32, 4
            )
            assert torch.equal(embeds, payload)
            assert got_lens.tolist() == seqlens.tolist()
    assert store.data == {}
