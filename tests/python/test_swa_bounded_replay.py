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

"""Opt-in, collective layout, and cache contracts of approximate SWA replay."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from xllm.python.layers.sequence_parallel_metadata import build_flashcomm1_layout
from xllm.python.model_executor.forward_context import (
    ForwardContext,
    forward_context,
    get_forward_context,
    persistent_aux_capture,
)
from xllm.python.models import swa_bounded_replay
from xllm.python.models.deepseek_v41 import CSA2LayerPlan, DeepseekV41Config
from xllm.python.models.swa_bounded_replay import (
    run_swa_bounded_layers,
    should_run_swa_bounded_replay,
    validate_swa_bounded_replay,
)


def _config(**overrides: object) -> DeepseekV41Config:
    return DeepseekV41Config.from_dict(
        dict(
            n_layers=40,
            compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
            kv_source_layer_ids=[2, 8, 14, 20],
            index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
            candidate_source_layer_id=20,
            **overrides,
        )
    )


def _validate(cfg: DeepseekV41Config) -> None:
    plan = CSA2LayerPlan.build(cfg.n_layers, cfg.compress_ratios, cfg.kv_source_layer_ids, cfg.index_source_layer_ids)
    validate_swa_bounded_replay(cfg, plan)


def test_opt_in_and_unsupported_configurations() -> None:
    cfg = _config()
    assert not cfg.enable_swa_bounded_replay
    _validate(replace(cfg, cp_size=2))
    cfg = replace(cfg, enable_swa_bounded_replay=True)
    _validate(cfg)
    _validate(replace(cfg, cp_size=2, layers_to_capture=[37, 38, 39]))
    for changes in (
        dict(window_size=256),
        dict(candidate_source_layer_id=14),
        dict(engram_layer_ids=[21]),
    ):
        with pytest.raises(ValueError, match="SWA bounded replay"):
            _validate(replace(cfg, **changes))


def test_selection_is_collective_symmetric_and_excludes_graph_decode() -> None:
    metadata = SimpleNamespace(dp_execution_token_counts=(1024, 1, 1, 1))
    context = ForwardContext(None, torch.device("cpu"), metadata, [])
    assert not should_run_swa_bounded_replay(False, context)
    assert should_run_swa_bounded_replay(True, context)
    assert not should_run_swa_bounded_replay(True, replace(context, execution_state=object()))
    metadata.dp_execution_token_counts = (1, 1, 1, 1)
    assert not should_run_swa_bounded_replay(True, context)


@dataclass
class _Dsa:
    seq_lens_q: torch.Tensor
    max_query_len: int
    input_positions: torch.Tensor
    slot_mappings: list[list[torch.Tensor | None]]
    seq_lens: torch.Tensor


@pytest.mark.parametrize("rows,logical_rows", [(1024, 1024), (1, 0)])
def test_compaction_preserves_source_cache_and_final_output_slot(
    rows: int, logical_rows: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        swa_bounded_replay.distributed,
        "dp_all_gather",
        lambda value, counts, rank: torch.tensor([128, 1]),
        raising=False,
    )
    positions = torch.arange(rows)
    compressed_slots = torch.arange(max(1, rows // 2))
    dsa = _Dsa(
        torch.tensor([logical_rows]),
        rows,
        positions,
        [[positions, compressed_slots, None], [positions]],
        torch.tensor([4096]),
    )
    metadata = SimpleNamespace(
        dsa_metadata=dsa,
        dp_execution_token_counts=(1024, 1),
        raw_dp_execution_token_counts=(1024, 0),
    )
    context = ForwardContext(None, torch.device("cpu"), metadata, [])
    seen: list[int] = []

    def source_layer(
        hidden: torch.Tensor,
        pos: torch.Tensor,
        rope: object,
        ids: torch.Tensor,
        pre_mix: torch.Tensor,
        hashes: object,
        mask: object,
        sp_metadata: object = None,
        swa_replay: swa_bounded_replay.SwaReplayBatch | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert swa_replay is not None
        assert hidden.size(0) == rows
        assert pos.size(0) == rows
        assert swa_replay.source_q_lens == (logical_rows,)
        seen.append(hidden.size(0))
        return swa_replay.select(hidden, sp_metadata) + 1, swa_replay.select(pre_mix, sp_metadata)

    def consumer_layer(
        hidden: torch.Tensor,
        pos: torch.Tensor,
        rope: object,
        ids: torch.Tensor,
        pre_mix: torch.Tensor,
        hashes: object,
        mask: object,
        sp_metadata: object = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        active = get_forward_context()
        assert active.metadata.swa_bounded_replay_active
        assert active.metadata.dp_execution_token_counts == (128, 1)
        assert active.metadata.raw_dp_execution_token_counts == (128, 0)
        assert active.metadata.dsa_metadata.seq_lens is dsa.seq_lens
        compact_slots, other_layer_slots = active.metadata.dsa_metadata.slot_mappings
        torch.testing.assert_close(compact_slots[0], positions[-min(rows, 128) :])
        assert other_layer_slots[0] is compact_slots[0]
        if rows > 1:
            assert compact_slots[1] is compressed_slots
        assert compact_slots[2] is None
        assert active.metadata.dsa_metadata.seq_lens_q.item() == min(logical_rows, 128)
        assert hidden.size(0) == min(rows, 128)
        assert pos[-1].item() == rows - 1
        seen.append(hidden.size(0))
        return hidden + 1, pre_mix

    last = SimpleNamespace(hc=SimpleNamespace(hc_pre=lambda h, mix: h[:, 0]))

    class _LastLayer:
        hc = last.hc

        def __call__(self, *args: object, sp_metadata: object = None) -> tuple[torch.Tensor, torch.Tensor]:
            return consumer_layer(*args, sp_metadata=sp_metadata)

    model = SimpleNamespace(
        cfg=SimpleNamespace(dp_rank=0, enable_flashcomm1=False),
        aux_hidden_capture=SimpleNamespace(finalize=lambda hidden, buffer: hidden),
        layers=[None] * 20 + [source_layer] + [consumer_layer] * 18 + [_LastLayer()],
        csa2_plan=SimpleNamespace(mode=lambda index: index),
        _layer_rope_cache=lambda mode: None,
        norm=lambda hidden: hidden,
    )
    hidden = torch.arange(rows, dtype=torch.float32).view(rows, 1, 1)
    with forward_context(context):
        output = run_swa_bounded_layers(model, context, hidden, torch.ones(rows, 1), positions, positions)
    assert len(seen) == 20
    assert seen[0] == rows and all(count == min(rows, 128) for count in seen[1:])
    assert output.shape == (rows, 1)
    assert output[-1].item() == rows - 1 + 20
    assert torch.count_nonzero(output[: max(0, rows - 128)]) == 0
    assert dsa.seq_lens_q.item() == logical_rows
    assert metadata.dp_execution_token_counts == (1024, 1)


@pytest.mark.parametrize("persistent", [False, True])
def test_multiple_requests_keep_each_final_row_and_aux_capture(
    persistent: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllm.python.models.aux_hidden_capture import AuxHiddenCapture

    lengths = [200, 3, 180]
    total = sum(lengths)
    positions = torch.arange(total)
    dsa = _Dsa(torch.tensor(lengths), 200, positions, [[positions]], torch.tensor([200, 3, 180]))
    metadata = SimpleNamespace(
        dsa_metadata=dsa, dp_execution_token_counts=(total,), raw_dp_execution_token_counts=(total,)
    )
    context = ForwardContext(None, torch.device("cpu"), metadata, [])
    capture = AuxHiddenCapture((37, 38, 39), persistent_buffer=persistent)
    hidden = positions.float().view(-1, 1, 1)
    with persistent_aux_capture() if persistent else nullcontext():
        aux_buffer = capture.create_buffer(hidden.mean(1))

    class _Layer:
        hc = SimpleNamespace(hc_pre=lambda value, mix: value[:, 0])

        def __call__(
            self,
            *args: object,
            sp_metadata: object = None,
            swa_replay: swa_bounded_replay.SwaReplayBatch | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if swa_replay is not None:
                return swa_replay.select(args[0], sp_metadata) + 1, swa_replay.select(args[4], sp_metadata)
            active = get_forward_context().metadata
            assert active.dp_execution_token_counts == (259,)
            assert active.dsa_metadata.seq_lens_q.tolist() == [128, 3, 128]
            return args[0] + 1, args[4]

    model = SimpleNamespace(
        cfg=SimpleNamespace(enable_flashcomm1=False),
        layers=[None] * 20 + [_Layer() for _ in range(20)],
        csa2_plan=SimpleNamespace(mode=lambda layer_id: layer_id),
        _layer_rope_cache=lambda mode: None,
        norm=lambda value: value,
        aux_hidden_capture=capture,
    )
    kept = torch.cat((torch.arange(72, 200), torch.arange(200, 203), torch.arange(255, 383)))
    with forward_context(context):
        result = run_swa_bounded_layers(model, context, hidden, torch.ones(total, 1), positions, positions, aux_buffer)
    output, aux = (result, capture.buffer) if persistent else result
    torch.testing.assert_close(output[kept, 0], kept.float() + 20, rtol=0, atol=0)
    # Capture takes the stream entering each layer, so layers 37/38/39 see 17/18/19
    # increments while the output has all 20.
    expected_aux = kept.float().unsqueeze(-1) + torch.tensor([17, 18, 19])
    torch.testing.assert_close(aux[kept], expected_aux, rtol=0, atol=0)
    for dropped in (slice(0, 72), slice(203, 255)):
        assert torch.count_nonzero(output[dropped]) == 0
        assert torch.count_nonzero(aux[dropped]) == 0

    # Also verify FlashComm1 shard reuse when a DP replica retains all local rows.
    fc1_pos = torch.arange(64)
    fc1_meta = SimpleNamespace(
        dsa_metadata=_Dsa(torch.tensor([64]), 64, fc1_pos, [], torch.tensor([64])),
        dp_execution_token_counts=(1024, 64),
        raw_dp_execution_token_counts=(1024, 64),
        dp_is_decode=(0, 0),
    )
    monkeypatch.setattr(
        swa_bounded_replay.distributed,
        "dp_all_gather",
        lambda value, counts, rank: torch.tensor([128, 64]),
        raising=False,
    )
    fc1_cfg = SimpleNamespace(
        enable_flashcomm1=True, flashcomm1_min_prefill_tokens=128, tp_size=2, tp_rank=1, dp_size=2, dp_rank=1
    )
    fc1_ctx = ForwardContext(None, torch.device("cpu"), fc1_meta, [])
    original_sp = build_flashcomm1_layout(fc1_cfg, fc1_ctx, fc1_pos.numel())
    batch = swa_bounded_replay._prepare_replay_batch(SimpleNamespace(cfg=fc1_cfg), fc1_ctx, fc1_pos, fc1_pos)
    assert original_sp is not None and batch.sp_metadata is not None
    assert original_sp.ep_layout.dispatch_counts != batch.sp_metadata.ep_layout.dispatch_counts
    monkeypatch.setattr(
        swa_bounded_replay, "sp_all_gather", lambda *_: pytest.fail("unchanged TP shards should not be gathered")
    )
    shard = fc1_pos[original_sp.local_offset : original_sp.local_offset + original_sp.local_rows]
    assert batch.select(shard, original_sp) is shard


@pytest.mark.parametrize("source_q_len,replayed_suffix", [(128, False), (1024, False), (128, True)])
@pytest.mark.parametrize("rank", [None, 0, 1, 2, 3])
def test_smla_visibility_masks_only_the_missing_consumer_prefix(
    source_q_len: int, replayed_suffix: bool, rank: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllm.python.attention.csa2_attention import Csa2AttentionBackend

    backend = object.__new__(Csa2AttentionBackend)
    backend.window_size = 128
    backend.scale = 0.5
    monkeypatch.setattr(torch.ops.xllm_ops, "smla_va_metadata", lambda *args, **kwargs: None, raising=False)
    seen: list[torch.Tensor] = []

    def attention(query: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor, None]:
        seen.append(kwargs["ori_topk_length"])
        return query, None

    monkeypatch.setattr(torch.ops.xllm_ops, "smla_va", attention, raising=False)
    context = ForwardContext(backend, torch.device("cpu"), SimpleNamespace(), [])
    layer = SimpleNamespace(mode=SimpleNamespace(compress_ratio=0), attn_sink=None)
    local_rows = 128 if rank is None else 32
    local_end = 1024 if rank is None else 896 + 32 * (rank + 1)
    with forward_context(context):
        backend._smla_attention(
            torch.zeros(local_rows, 2, 8),
            torch.zeros(128 + source_q_len, 8),
            layer,
            torch.tensor([local_end]),
            torch.tensor([1024]),
            source_q_len,
            local_rows,
            0,
            None,
            SimpleNamespace(),
            torch.zeros(2),
            replayed_suffix=replayed_suffix,
        )
    expected = torch.arange(1, 129, dtype=torch.int32) if replayed_suffix else torch.full((128,), 128)
    if rank is not None:
        expected = expected[rank * 32 : (rank + 1) * 32]
    torch.testing.assert_close(seen[0].flatten(), expected, check_dtype=False)


@pytest.mark.parametrize("drop", [0, 72])
def test_reference_attention_never_reads_dropped_consumer_ring(drop: int) -> None:
    """Reused/NaN ring rows below the replay floor cannot affect a suffix."""
    from xllm.python.attention.csa2_attention import Csa2AttentionBackend

    backend = object.__new__(Csa2AttentionBackend)
    backend.window_size = 128
    backend.scale = 1.0
    backend.index_topk = 0
    backend._kv_caches = [SimpleNamespace(swa=torch.full((1, 128, 1), 7.0))]
    backend._resolve_cache_mapping = lambda layer_id, ratio: SimpleNamespace(ori_cache_idx=0)
    reads: list[int] = []

    def gather(*args: object) -> torch.Tensor:
        reads.append(1)
        return torch.full((128, 1), float("nan") if drop else 7.0)

    backend._gather_swa_positions = gather
    metadata = SimpleNamespace(swa_bounded_replay_dropped_rows=(drop,))
    context = ForwardContext(backend, torch.device("cpu"), metadata, [])
    dsa = SimpleNamespace(block_tables=[[torch.tensor([[0]])]], seq_lens=torch.tensor([200]))
    layer = SimpleNamespace(mode=SimpleNamespace(compress_ratio=0), layer_id=0, attn_sink=torch.zeros(1))
    shared = SimpleNamespace(query_layout=None)
    with forward_context(context):
        result = backend._csa2_attention(
            torch.zeros(128, 1, 1), torch.ones(128, 1), layer, dsa, [128], torch.tensor([200]), None, shared
        )
    assert bool(reads) == (drop == 0)
    expected_first = 1.0 / 2 if drop else (72 * 7.0 + 1) / 74
    torch.testing.assert_close(result[0, 0, 0], torch.tensor(expected_first))
    assert torch.isfinite(result).all()


@pytest.mark.parametrize("length", [1, 127, 128, 129, 140, 2048])
def test_replay_selection_uses_one_sliding_window(length: int) -> None:
    context = ForwardContext(None, torch.device("cpu"), SimpleNamespace(dp_execution_token_counts=(length, 1)), [])
    assert should_run_swa_bounded_replay(True, context) == (length > 128)


@pytest.mark.parametrize("mode", ["single", "dsa_cp", "pcp"])
def test_source_compaction_matches_full_source_and_consumers(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compacting at the last KV source writes identical caches and suffix outputs.

    Verifies single-rank, SWA prefix replay (read-only shared main KV), TP-based
    DSA CP (no query-metadata redistribution), and Prefill CP exiting before the
    source layer without integer collectives.
    """
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, local

    from tests.python.test_deepseek_v41_model import (
        _DEEPSEEK_V41_FORWARD_CONFIG,
        _allocate_v41_layer_caches,
        _make_csa2_backend,
        _make_forward_lm,
        _random_init_v41,
    )
    from xllm.python import distributed
    from xllm.python.model_executor.cp_utils import CpContext
    from xllm.python.model_executor.dsa_cp import DsaCpRuntime
    from xllm.python.models import deepseek_v41 as v41

    monkeypatch.setattr(swa_bounded_replay, "SWA_BOUNDED_QUERY_ROWS", 4)
    monkeypatch.setattr(swa_bounded_replay, "SWA_BOUNDED_SOURCE_LAYER", 4)
    monkeypatch.setattr(v41, "SWA_BOUNDED_SOURCE_LAYER", 4)
    lm_ref = _make_forward_lm(torch.float32, seed=29)
    cfg = lm_ref.cfg
    source_id = cfg.candidate_source_layer_id
    assert source_id == 4 and cfg.n_layers == 6
    prefix, chunk = 15, 13
    end = prefix + chunk
    prefix_replay_end = 18
    gen = torch.Generator().manual_seed(131)
    hidden_full = torch.randn(end, cfg.hc_mult, cfg.hidden_size, generator=gen)
    pre_mix_full = torch.softmax(torch.randn(end, cfg.hc_mult, generator=gen), dim=-1)
    positions = torch.arange(end)
    input_ids = torch.arange(end, dtype=torch.int64)
    tables = [torch.tensor([[1, 2]], dtype=torch.int32), torch.tensor([[1]], dtype=torch.int32)]

    def run_single(compact: bool) -> tuple[torch.Tensor, object]:
        backend = _make_csa2_backend(cfg)
        caches = _allocate_v41_layer_caches(cfg, 1, torch.float32, reserve_token_sink=True, swa_blocks_per_seq=2)
        backend.bind_kv_caches(caches)
        lm = _make_forward_lm(torch.float32, seed=29)
        for s, e, replay_end in ((0, prefix, 0), (prefix, end, prefix_replay_end)):
            dsa = backend._builder.build(tables, [e], [e - s], positions[s:e], None, s == 0, True)
            if replay_end:
                dsa = replace(dsa, swa_prefix_replay_ends=(replay_end,), context_lengths_host=(e,))
            meta = SimpleNamespace(
                dsa_metadata=dsa,
                dp_execution_token_counts=(e - s,),
                raw_dp_execution_token_counts=(e - s,),
            )
            backend.prepare(meta)
            ctx = ForwardContext(backend, torch.device("cpu"), meta, [])
            with torch.inference_mode(), forward_context(ctx):
                if compact and s > 0:
                    out = run_swa_bounded_layers(
                        lm.model, ctx, hidden_full[s:e], pre_mix_full[s:e], positions[s:e], input_ids[s:e]
                    )
                else:
                    h, pm = hidden_full[s:e], pre_mix_full[s:e]
                    for lid in range(source_id, cfg.n_layers):
                        h, pm = lm.model.layers[lid](
                            h,
                            positions[s:e],
                            lm.model._layer_rope_cache(lm.model.csa2_plan.mode(lid)),
                            input_ids[s:e],
                            pm,
                        )
                    out = lm.model.norm(lm.model.layers[-1].hc.hc_pre(h, pm))
        return out[-4:], caches[source_id]

    if mode == "single":
        expected, full_cache = run_single(False)
        actual, compact_cache = run_single(True)
        for name in ("swa", "key", "index", "indexer_scale"):
            torch.testing.assert_close(getattr(compact_cache, name), getattr(full_cache, name), atol=0, rtol=0)
        assert actual.shape == expected.shape and torch.isfinite(actual).all()
        return

    world = 2
    barrier = Barrier(world)
    state = local()
    buf: dict[int, torch.Tensor] = {}

    if mode == "pcp":

        def cp_all_gather(value: torch.Tensor, dim: int, size: int, group: str) -> torch.Tensor:
            assert dim == 0 and size == world and group == "cp"
            assert value.is_floating_point()
            buf[state.rank] = value.clone()
            barrier.wait(timeout=20)
            result = torch.cat([buf[r] for r in range(world)], dim=0)
            barrier.wait(timeout=20)
            return result

        monkeypatch.setattr(distributed, "all_gather", cp_all_gather, raising=False)
        pcp_cfg = {
            **_DEEPSEEK_V41_FORWARD_CONFIG,
            "device": "cpu",
            "dtype": torch.float32,
            "engram_layer_ids": [],
            "layers_to_capture": [4, 5],
        }
        torch.manual_seed(31)
        base_lm = v41.DeepseekV41ForCausalLM(pcp_cfg)
        _random_init_v41(base_lm)
        base_lm.model.cfg = replace(base_lm.model.cfg, enable_swa_bounded_replay=True)

        def make_cp_context(q_len: int, kv_len: int, rank: int) -> CpContext:
            width = (q_len + 2 * world - 1) // (2 * world)
            total_local = 2 * width
            rank_shards = []
            for r in range(world):
                parts = []
                for c in (r, 2 * world - 1 - r):
                    lo = c * width
                    hi = min(lo + width, q_len)
                    parts.extend(range(lo, hi) if lo < hi else [])
                    parts.extend([-1] * (width - max(0, hi - lo)))
                rank_shards.append(parts)
            restore = [0] * q_len
            for r, parts in enumerate(rank_shards):
                for slot, gidx in enumerate(parts):
                    if gidx >= 0:
                        restore[gidx] = r * total_local + slot
            restore_t = torch.tensor(restore, dtype=torch.int64)
            rank_major = torch.zeros(world * total_local, dtype=torch.int64)
            rank_major.index_copy_(0, restore_t, torch.arange(q_len))
            shard = torch.tensor(rank_shards[rank], dtype=torch.int64)
            queries = [i for i, v in enumerate(rank_shards[rank]) if v >= 0]
            ends, kv_ends, running = [], [], 0
            for c in (rank, 2 * world - 1 - rank):
                cnt = max(0, min(width, q_len - c * width))
                if cnt:
                    running += cnt
                    ends.append(running)
                    kv_ends.append(kv_len - q_len + c * width + cnt)
            return CpContext(
                cp_size=world,
                cp_rank=rank,
                total_local=total_local,
                shard_index=shard,
                shard_gather_index=shard.clamp_min(0),
                shard_valid_mask=shard >= 0,
                restore_index=restore_t,
                rank_major_index=rank_major,
                query_index=torch.tensor(queries, dtype=torch.int64),
                q_cu_seqlens=ends,
                q_cu_seqlens_tensor=torch.tensor(ends, dtype=torch.int32),
                kv_gather_index=torch.empty(0, dtype=torch.int64),
                kv_cu_seqlens=[],
                segment_seq_indices=torch.zeros(len(ends), dtype=torch.int64),
                segment_kv_seq_lens=kv_ends,
                segment_kv_seq_lens_tensor=torch.tensor(kv_ends, dtype=torch.int32),
                has_prefix=kv_len > q_len,
            )

        def run_full_model(rank: int | None) -> tuple[torch.Tensor, torch.Tensor, object]:
            if rank is not None:
                state.rank = rank
            rank_cfg = pcp_cfg if rank is None else {**pcp_cfg, "cp_size": world, "cp_rank": rank}
            lm = v41.DeepseekV41ForCausalLM(rank_cfg)
            lm.load_state_dict(base_lm.state_dict())
            lm.model.cfg = replace(lm.model.cfg, enable_swa_bounded_replay=True)
            backend = _make_csa2_backend(lm.cfg)
            caches = _allocate_v41_layer_caches(lm.cfg, 1, torch.float32, reserve_token_sink=True, swa_blocks_per_seq=2)
            backend.bind_kv_caches(caches)
            tokens = input_ids % lm.cfg.vocab_size
            for s, e, replay_end in ((0, prefix, 0), (prefix, end, prefix_replay_end)):
                dsa = backend._builder.build(tables, [e], [e - s], positions[s:e], None, s == 0, True)
                if replay_end:
                    dsa = replace(dsa, swa_prefix_replay_ends=(replay_end,), context_lengths_host=(e,))
                cp_ctx = None if rank is None else make_cp_context(e - s, e, rank)
                meta = SimpleNamespace(
                    dsa_metadata=dsa,
                    dp_execution_token_counts=(e - s,),
                    raw_dp_execution_token_counts=(e - s,),
                    is_prefill=s == 0,
                    is_chunked_prefill=s > 0,
                    is_mixed=False,
                    is_spec_verify=False,
                    q_seq_lens_host=torch.tensor([e - s], dtype=torch.int32),
                )
                backend.prepare(meta)
                backend.prepare_dsa_metadata_for_forward = lambda m, d=dsa: setattr(m, "dsa_metadata", d)
                ctx = ForwardContext(backend, torch.device("cpu"), meta, [], cp_context=cp_ctx)
                with torch.inference_mode(), forward_context(ctx):
                    out, aux = lm.model(tokens[s:e], positions[s:e])
            return out[-4:], aux[-4:], caches[source_id]

        ref_out, ref_aux, ref_cache = run_full_model(None)
        with ThreadPoolExecutor(max_workers=world) as pool:
            results = list(pool.map(run_full_model, range(world)))
        assert torch.isfinite(ref_out).all() and ref_out.abs().max() > 0
        for out, aux, cache in results:
            torch.testing.assert_close(out, ref_out, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(aux, ref_aux, atol=2e-5, rtol=2e-5)
            for name in ("swa", "key", "index", "indexer_scale"):
                torch.testing.assert_close(getattr(cache, name), getattr(ref_cache, name), atol=1e-5, rtol=1e-5)
        return

    # TP=2 DSA CP: source layer compacts directly and consumers reuse the compact
    # DsaCpRuntime & candidate pool without any query-metadata redistribution.
    def all_to_all(send: torch.Tensor, world_size: int, group_name: str) -> torch.Tensor:
        assert world_size == world and group_name == "tp"
        buf[state.rank] = send.clone()
        barrier.wait(timeout=20)
        parts = [buf[r].chunk(world, dim=0)[state.rank] for r in range(world)]
        result = torch.cat(parts, dim=0)
        barrier.wait(timeout=20)
        return result

    def all_reduce(tensor: torch.Tensor) -> torch.Tensor:
        buf[state.rank] = tensor.clone()
        barrier.wait(timeout=20)
        total = sum(buf[r] for r in range(world))
        tensor.copy_(total)
        barrier.wait(timeout=20)
        return tensor

    monkeypatch.setattr(distributed, "all_to_all", all_to_all, raising=False)
    monkeypatch.setattr(distributed, "tp_all_reduce", all_reduce, raising=False)

    ref_out, ref_cache = run_single(True)

    def build_dsa_cp_lm(rank: int) -> v41.DeepseekV41ForCausalLM:
        rank_cfg = {
            **_DEEPSEEK_V41_FORWARD_CONFIG,
            "device": "cpu",
            "dtype": torch.float32,
            "tp_size": world,
            "tp_rank": rank,
            "ep_size": 1,
            "ep_rank": 0,
            "moe_tp_size": 1,
            "enable_dsa_cp": True,
        }
        lm = v41.DeepseekV41ForCausalLM(rank_cfg)
        for lid in range(source_id, cfg.n_layers):
            src_sd = lm_ref.model.layers[lid].state_dict()
            dst_sd = {
                k: v.chunk(world, dim=0)[rank].clone()
                if k == "self_attn.o_a_proj.weight"
                else (v.chunk(world, dim=1)[rank].clone() if k == "self_attn.o_b_proj.weight" else v.clone())
                for k, v in src_sd.items()
            }
            lm.model.layers[lid].load_state_dict(dst_sd)
        lm.model.norm.load_state_dict(lm_ref.model.norm.state_dict())
        return lm

    def run_rank(rank: int) -> tuple[torch.Tensor, object, tuple[int, ...]]:
        state.rank = rank
        lm = build_dsa_cp_lm(rank)
        backend = _make_csa2_backend(lm.cfg)
        caches = _allocate_v41_layer_caches(lm.cfg, 1, torch.float32, reserve_token_sink=True, swa_blocks_per_seq=2)
        backend.bind_kv_caches(caches)
        for s, e, replay_end in ((0, prefix, 0), (prefix, end, prefix_replay_end)):
            dsa = backend._builder.build(tables, [e], [e - s], positions[s:e], None, s == 0, True)
            if replay_end:
                dsa = replace(dsa, swa_prefix_replay_ends=(replay_end,), context_lengths_host=(e,))
            meta = SimpleNamespace(
                dsa_metadata=dsa,
                dp_execution_token_counts=(e - s,),
                raw_dp_execution_token_counts=(e - s,),
            )
            backend.prepare(meta)
            ctx = ForwardContext(backend, torch.device("cpu"), meta, [])
            with torch.inference_mode(), forward_context(ctx):
                if s > 0:
                    batch = swa_bounded_replay._prepare_replay_batch(lm.model, ctx, positions[s:e], input_ids[s:e])
                    h, pm = lm.model.layers[source_id](
                        hidden_full[s:e],
                        positions[s:e],
                        lm.model._layer_rope_cache(lm.model.csa2_plan.mode(source_id)),
                        input_ids[s:e],
                        pre_mix_full[s:e],
                        swa_replay=batch,
                    )
                    cp_plan = batch.context.layer_shared_cache[DsaCpRuntime].plan
                    out = swa_bounded_replay._run_consumers(lm.model, batch, h, pm, e - s, None)
                else:
                    h, pm = hidden_full[s:e], pre_mix_full[s:e]
                    for lid in range(source_id, cfg.n_layers):
                        h, pm = lm.model.layers[lid](
                            h,
                            positions[s:e],
                            lm.model._layer_rope_cache(lm.model.csa2_plan.mode(lid)),
                            input_ids[s:e],
                            pm,
                        )
        return out[-4:], caches[source_id], cp_plan.global_q_lens

    with ThreadPoolExecutor(max_workers=world) as pool:
        results = list(pool.map(run_rank, range(world)))
    for out, cache, compact_q_lens in results:
        assert compact_q_lens == (4,)
        torch.testing.assert_close(out, ref_out, atol=2e-5, rtol=2e-5)
        for name in ("swa", "key", "index", "indexer_scale"):
            torch.testing.assert_close(getattr(cache, name), getattr(ref_cache, name), atol=0, rtol=0)
