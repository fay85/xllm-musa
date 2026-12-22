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

import pytest

from xllm.python_v2.model_executor.graph_warmup import GraphWarmupPlan


def test_graph_warmup_plan_maps_token_rows_for_width_one() -> None:
    plan = GraphWarmupPlan.from_token_rows((1, 2, 4), query_width=1, max_requests=4)

    assert tuple((bucket.token_rows, bucket.request_capacity) for bucket in plan.buckets) == (
        (1, 1),
        (2, 2),
        (4, 4),
    )
    assert plan.bucket_for(3).token_rows == 4


def test_graph_warmup_plan_maps_token_rows_for_query_width() -> None:
    plan = GraphWarmupPlan.from_token_rows((4, 8, 16), query_width=4, max_requests=4)

    assert tuple((bucket.token_rows, bucket.request_capacity) for bucket in plan.buckets) == (
        (4, 1),
        (8, 2),
        (16, 4),
    )
    assert plan.bucket_for(9).token_rows == 16


def test_graph_warmup_plan_rejects_incomplete_query_blocks() -> None:
    with pytest.raises(ValueError, match="complete query blocks"):
        GraphWarmupPlan.from_token_rows((4, 6), query_width=4, max_requests=4)


def test_musa_graph_buckets_match_request_warmup_and_draft_layouts() -> None:
    from xllm.python_v2.platforms.musa.runners.musa_graph import decode_graph_capture_sizes

    config = {"max_seqs_per_batch": 64, "dp_size": 2, "max_tokens_per_batch": 256}
    assert decode_graph_capture_sizes(config, 1) == (1, 2, 4, 8, 12, 16, 24, 32)
    verify = decode_graph_capture_sizes(config, 4)
    draft = decode_graph_capture_sizes({**config, "is_draft_engine": True, "num_draft_steps": 3}, 1)
    assert verify == tuple(size * 4 for size in draft)
    assert decode_graph_capture_sizes({**config, "graph_capture_sizes": (1, 3, 8)}, 4) == (4, 12, 32)
    assert decode_graph_capture_sizes({**config, "max_seqs_per_batch": 6}, 1) == (1, 2, 3)
    limited = decode_graph_capture_sizes({**config, "max_tokens_per_batch": 100}, 4)
    assert limited[-1] == 96
    with pytest.raises(ValueError, match="capacity"):
        decode_graph_capture_sizes({**config, "graph_capture_sizes": (64,)}, 1)


def test_attention_warmup_covers_length_policies_and_local_boundary() -> None:
    from xllm.python_v2.platforms.musa.ops.attention.fa3_warmup import _representative_lengths

    def select(length: int) -> tuple[object, ...]:
        return (min(length, 16), length <= 256, length <= 1024)

    lengths = _representative_lengths(4096, select, boundaries=(1024, 1025, 8192))
    assert {select(length) for length in lengths} == {select(length) for length in range(1, 4097)}
    assert max(lengths) <= 4096
    assert len(lengths) == len({select(length) for length in lengths})


def test_eager_prefill_warmup_covers_single_token_with_consistent_cache_metadata() -> None:
    import torch
    import torch.nn as nn

    from xllm.python_v2.model_executor.forward_context import get_execution_context
    from xllm.python_v2.model_executor.input_batch import InputBatch
    from xllm.python_v2.model_executor.model_input import ModelInput
    from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
    from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadata, GdnMetadataBuilder
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import (
        PagedAttentionMetadata,
        PagedAttentionMetadataBuilder,
    )
    from xllm.python_v2.platforms.musa.ops.cache import LayerCache
    from xllm.python_v2.platforms.musa.runners.eager import EagerRunner

    lengths: list[int] = []

    class Model(nn.Module):
        def forward(
            self, tokens: torch.Tensor, positions: torch.Tensor, embedding: torch.Tensor | None
        ) -> torch.Tensor:
            attention = get_execution_context(PagedAttentionMetadata)
            gdn = get_execution_context(GdnMetadata)
            assert attention.query_lengths == attention.kv_lengths == (tokens.numel(),)
            assert gdn.cu_seqlens.tolist() == [0, tokens.numel()]
            assert not gdn.has_initial_state.any()
            lengths.append(tokens.numel())
            return tokens + positions

    caches = (
        LayerCache(
            key=torch.zeros(2, 4, 1, 4, dtype=torch.bfloat16), value=torch.zeros(2, 4, 1, 4, dtype=torch.bfloat16)
        ),
        LayerCache(conv=torch.zeros(3, 3, 4, dtype=torch.bfloat16), ssm=torch.zeros(3, 1, 2, 2)),
    )
    attention = PagedAttentionMetadataBuilder((0,), 1, 4, 8)
    gdn = GdnMetadataBuilder((1,), 4, 1, 2, 2)
    for builder in (attention, gdn):
        builder.bind_kv_caches(caches)
    tokens, positions = torch.arange(4), torch.arange(4)
    batch = InputBatch(tokens, positions, 1, 4, (4,), (0,), (0, 4), (True,), 4)
    metadata = AttentionMetadataView(
        slot_mapping=torch.arange(4, dtype=torch.int32),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([4], dtype=torch.int32),
        linear_state_indices=torch.tensor([1], dtype=torch.int32),
        has_initial_state=torch.tensor([False]),
        q_cu_seq_lens=torch.tensor([0, 4], dtype=torch.int32),
        is_prefill=True,
        kv_seq_lens_host_values=(4,),
        q_cu_seq_lens_host_values=(0, 4),
    )
    inputs = ModelInput(tokens, positions, batch, metadata=metadata)
    runner = EagerRunner(Model(), (attention, gdn))
    torch.testing.assert_close(runner.warmup(inputs), tokens + positions)
    runner.warmup(inputs)
    assert lengths == [1, 4, 4]
    runner.reset_graphs()
    runner.warmup(inputs)
    assert lengths == [1, 4, 4, 1, 4]


@pytest.mark.parametrize("cache_dtype", ("bfloat16", "float8_e4m3fn"))
def test_attention_warmup_precedes_capture_and_reuses_bound_geometry(
    monkeypatch: pytest.MonkeyPatch, cache_dtype: str
) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    import torch
    import torch.nn as nn

    from xllm.python_v2.model_executor.runtime_input import RuntimeInput
    from xllm.python_v2.platforms.musa import executor as musa_executor
    from xllm.python_v2.platforms.musa.models.qwen3 import Qwen3Attention, Qwen3Config
    from xllm.python_v2.platforms.musa.models.qwen3_vl import Qwen3VLVisionAttention
    from xllm.python_v2.platforms.musa.ops.attention import fa3_warmup
    from xllm.python_v2.platforms.musa.ops.cache import LayerCache

    config = Qwen3Config(hidden_size=64, n_heads=1, n_kv_heads=1, head_dim=64, max_position_embeddings=4096)
    model = nn.ModuleList(
        [
            Qwen3Attention(config, 0, torch.bfloat16, torch.device("cpu")),
            Qwen3VLVisionAttention(64, 1, dtype=torch.bfloat16, device=torch.device("cpu")),
        ]
    )
    events: list[object] = []
    output = object()

    def run(event: str) -> object:
        events.append(event)
        return output

    backend = SimpleNamespace(
        models={"model": model},
        bind_kv_caches=lambda caches: None,
        reset_graphs=lambda: None,
        warmup_one=lambda inputs: run("capture"),
        validate_graph_capture=lambda: run("validate"),
        execute_model=lambda inputs: run("execute"),
    )
    monkeypatch.setattr(musa_executor.ModelExecutor, "from_model", lambda *args, **kwargs: backend)
    monkeypatch.setattr(fa3_warmup, "warmup_attention", lambda config, **limits: events.append((config, limits)))
    executor = musa_executor.MusaExecutor(
        model, {"device": "cpu", "max_tokens_per_batch": 512, "enable_graph": True, "dp_size": 2}, 64
    )
    key = torch.empty((1, 128, 1, 64), dtype=getattr(torch, cache_dtype))
    executor.bind_kv_caches((LayerCache(key=key, value=key),))
    request = RuntimeInput(
        input_ids=torch.tensor([1]),
        positions=torch.tensor([1]),
        metadata=SimpleNamespace(slot_mapping=torch.tensor([0])),
        input_batch_metadata=SimpleNamespace(
            num_reqs=1,
            num_tokens=1,
            num_scheduled_tokens=(1,),
            num_computed_tokens=(1,),
            query_start_loc=(0, 1),
            is_prefilling=(False,),
        ),
        is_graph_warmup=True,
    )
    assert executor.execute(request) is output
    assert executor.execute(request) is output
    assert executor.execute(replace(request, is_graph_warmup=False)) is output
    assert events[0][0].page_size == 128
    assert events[0][0].cache_dtype == key.dtype
    assert events[0][1] == {
        "max_query_len": 512,
        "max_seq_len": 4096,
        "max_requests": 32,
        "batch_sizes": (1, 2, 4, 8, 12, 16, 24, 32),
    }
    assert events[1][0].causal is False
    assert events[2:] == ["capture", "capture", "validate", "execute"]

    model.cfg = SimpleNamespace(n_layers=1, layer_types=("full_attention",))
    draft = musa_executor.MusaExecutor(
        model,
        {
            "device": "cpu",
            "model_type": "qwen3_5_mtp",
            "is_draft_engine": True,
            "num_draft_steps": 3,
            "max_tokens_per_batch": 128,
            "enable_graph": True,
            "graph_capture_sizes": (1, 4, 8),
        },
        32,
    )
    assert draft._warmup_batch_sizes == (1, 4, 8)


def test_fa3_backend_import_preserves_nested_module_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    import sys

    from xllm.python_v2.platforms.musa.ops.attention import fa3_kernels

    orig_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "flash_attn_interface":
            raise ModuleNotFoundError("No module named 'missing_dep'", name="missing_dep")
        return orig_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "flash_attn_interface", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ModuleNotFoundError, match="missing_dep"):
        fa3_kernels.import_fa3_backend()


@pytest.mark.parametrize("decode", (True, False))
def test_fa3_warmup_paged_falls_back_to_mate_mha_interface(monkeypatch: pytest.MonkeyPatch, decode: bool) -> None:
    import sys
    from types import ModuleType

    import torch

    from xllm.python_v2.platforms.musa.ops.attention import fa3_warmup

    scheduler_calls: list[dict[str, object]] = []
    attn_calls: list[dict[str, object]] = []

    def fake_get_scheduler_metadata(
        *,
        batch_size: int,
        max_seqlen_q: int,
        max_seqlen_k: int,
        num_heads_q: int,
        num_heads_kv: int,
        headdim: int,
        headdim_v: int,
        seqused_k: torch.Tensor,
        qkv_dtype: torch.dtype,
        page_size: int,
        causal: bool,
        num_splits: int,
        cu_seqlens_q: torch.Tensor | None = None,
        window_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        scheduler_calls.append(
            {
                "batch_size": batch_size,
                "max_seqlen_q": max_seqlen_q,
                "max_seqlen_k": max_seqlen_k,
                "seqused_k": seqused_k,
                "cu_seqlens_q": cu_seqlens_q,
                "window_size": window_size,
                "page_size": page_size,
                "causal": causal,
                "num_splits": num_splits,
                "qkv_dtype": qkv_dtype,
                "num_heads_q": num_heads_q,
                "num_heads_kv": num_heads_kv,
                "headdim": headdim,
                "headdim_v": headdim_v,
            }
        )
        return torch.zeros(4, dtype=torch.int32)

    def fake_flash_attn_with_kvcache(*args: object, **kwargs: object) -> torch.Tensor:
        attn_calls.append({"args": args, "kwargs": kwargs})
        return args[0]

    import mate
    import mate.mha_interface  # noqa: F401 - ensure monkeypatch records real module before patching

    fake_mha = ModuleType("mate.mha_interface")
    fake_mha.get_scheduler_metadata = fake_get_scheduler_metadata
    fake_mha.flash_attn_with_kvcache = fake_flash_attn_with_kvcache

    monkeypatch.setitem(sys.modules, "flash_attn_interface", None)
    monkeypatch.setitem(sys.modules, "mate.mha_interface", fake_mha)
    monkeypatch.setattr(mate, "mha_interface", fake_mha)

    config = fa3_warmup.AttentionWarmupConfig(
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        causal=True,
        page_size=16,
    )
    fa3_warmup._warmup_paged(config, 1 if decode else 4, 32, 1, decode=decode)
    fa3_warmup._warmup_paged(config, 1 if decode else 4, 32, 1, decode=decode, single_split=True)

    assert scheduler_calls
    assert all(isinstance(call["seqused_k"], torch.Tensor) for call in scheduler_calls)
    assert len(attn_calls) == 2 * len(scheduler_calls)


def test_paged_graph_scheduler_allocation_and_replay_with_mate_mha_interface_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import ModuleType

    import torch

    from xllm.python_v2.model_executor.input_batch import InputBatch
    from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
    from xllm.python_v2.platforms.musa.execution_metadatas import paged_attention_metadata as paged_meta
    from xllm.python_v2.platforms.musa.execution_metadatas.mtp_draft_metadata import MtpDraftMetadata
    from xllm.python_v2.platforms.musa.ops.cache import LayerCache

    calls: list[dict[str, object]] = []

    def fake_get_scheduler_metadata(
        *,
        batch_size: int,
        max_seqlen_q: int,
        max_seqlen_k: int,
        num_heads_q: int,
        num_heads_kv: int,
        headdim: int,
        headdim_v: int,
        seqused_k: torch.Tensor,
        qkv_dtype: torch.dtype,
        page_size: int,
        causal: bool,
        num_splits: int,
        cu_seqlens_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        calls.append(
            {
                "batch_size": batch_size,
                "max_seqlen_q": max_seqlen_q,
                "max_seqlen_k": max_seqlen_k,
                "seqused_k": seqused_k.clone(),
                "cu_seqlens_q": cu_seqlens_q,
                "qkv_dtype": qkv_dtype,
                "page_size": page_size,
                "causal": causal,
                "num_splits": num_splits,
                "num_heads_q": num_heads_q,
                "num_heads_kv": num_heads_kv,
                "headdim": headdim,
                "headdim_v": headdim_v,
            }
        )
        return seqused_k.detach().to(torch.int32).clone()

    import mate
    import mate.mha_interface  # noqa: F401 - ensure monkeypatch records real module before patching

    fake_mha = ModuleType("mate.mha_interface")
    fake_mha.get_scheduler_metadata = fake_get_scheduler_metadata

    monkeypatch.setitem(sys.modules, "flash_attn_interface", None)
    monkeypatch.setitem(sys.modules, "mate.mha_interface", fake_mha)
    monkeypatch.setattr(mate, "mha_interface", fake_mha)
    monkeypatch.setattr(paged_meta, "_is_graph_scheduler_device", lambda device: True)

    builder = paged_meta.PagedAttentionMetadataBuilder.from_config(
        {
            "n_layers": 1,
            "layer_types": ("full_attention",),
            "n_kv_heads": 2,
            "n_heads": 4,
            "head_dim": 64,
            "tp_size": 1,
            "query_width": 1,
            "max_position_embeddings": 64,
        }
    )
    assert builder is not None
    key = torch.zeros((8, 16, 2, 64), dtype=torch.bfloat16)
    builder.bind_kv_caches([LayerCache(key=key, value=key.clone())])

    lengths = (4, 9)
    batch = InputBatch(
        input_ids=torch.zeros(2, dtype=torch.int64),
        positions=torch.arange(2),
        num_reqs=2,
        num_tokens=2,
        num_scheduled_tokens=(1, 1),
        num_computed_tokens=(3, 8),
        query_start_loc=(0, 1, 2),
        is_prefilling=(False, False),
        num_tokens_after_padding=2,
        sampling=MtpDraftMetadata(torch.tensor([1]), 2),
    )
    view = AttentionMetadataView(
        slot_mapping=torch.arange(2, dtype=torch.int32),
        block_table=torch.zeros((2, 4), dtype=torch.int32),
        kv_seq_lens=torch.tensor(lengths, dtype=torch.int32),
        linear_state_indices=None,
        q_cu_seq_lens=torch.arange(3, dtype=torch.int32),
        kv_seq_lens_host_values=lengths,
    )

    persistent = builder.allocate_persistent(batch, view)
    assert persistent.graph_scheduler is not None
    assert len(persistent.draft_step_schedulers) == 1
    assert len(calls) == 2

    builder.update_persistent(persistent, batch, view)
    assert persistent.graph_scheduler.tolist() == [4, 9]
    assert persistent.draft_step_schedulers[0].tolist() == [10]
    assert len(calls) == 4
    assert calls[2]["max_seqlen_k"] == max(lengths)
    assert calls[2]["num_splits"] == 1


def test_paged_graph_scheduler_real_musa_mate_mha_interface_only(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device unavailable")

    from xllm.python_v2.model_executor.input_batch import InputBatch
    from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import (
        PagedAttentionMetadataBuilder,
    )
    from xllm.python_v2.platforms.musa.ops.cache import LayerCache

    monkeypatch.setitem(sys.modules, "flash_attn_interface", None)
    device = torch.device("musa:0")
    builder = PagedAttentionMetadataBuilder.from_config(
        {
            "n_layers": 1,
            "layer_types": ("full_attention",),
            "n_kv_heads": 2,
            "n_heads": 8,
            "head_dim": 128,
            "tp_size": 1,
            "query_width": 1,
            "max_position_embeddings": 2048,
        }
    )
    assert builder is not None
    key = torch.zeros((32, 64, 2, 128), dtype=torch.bfloat16, device=device)
    builder.bind_kv_caches([LayerCache(key=key, value=key.clone())])

    def _make_batch_and_view(lengths: tuple[int, int]):
        batch = InputBatch(
            input_ids=torch.zeros(2, dtype=torch.int64, device=device),
            positions=torch.arange(2, device=device),
            num_reqs=2,
            num_tokens=2,
            num_scheduled_tokens=(1, 1),
            num_computed_tokens=(lengths[0] - 1, lengths[1] - 1),
            query_start_loc=(0, 1, 2),
            is_prefilling=(False, False),
            num_tokens_after_padding=2,
        )
        view = AttentionMetadataView(
            slot_mapping=torch.arange(2, dtype=torch.int32, device=device),
            block_table=torch.zeros((2, 32), dtype=torch.int32, device=device),
            kv_seq_lens=torch.tensor(lengths, dtype=torch.int32, device=device),
            linear_state_indices=None,
            q_cu_seq_lens=torch.arange(3, dtype=torch.int32, device=device),
            kv_seq_lens_host_values=lengths,
        )
        return batch, view

    short_batch, short_view = _make_batch_and_view((4, 9))
    long_batch, long_view = _make_batch_and_view((64, 1024))

    persistent = builder.allocate_persistent(short_batch, short_view)
    assert persistent.graph_scheduler is not None
    assert persistent.graph_scheduler.device == device
    assert persistent.graph_scheduler.dtype == torch.int32
    assert persistent.graph_scheduler.numel() > 0
    captured_shape = persistent.graph_scheduler.shape

    # Verify real MATE FA3 scheduler shape stays invariant across the 512-token
    # single-split / multi-split boundary during replay updates.
    for batch, view in ((short_batch, short_view), (long_batch, long_view), (short_batch, short_view)):
        builder.update_persistent(persistent, batch, view)
        assert persistent.graph_scheduler.shape == captured_shape


def test_gdn_prefill_sync_anchor_matching_and_false_positive_rejection() -> None:
    from pathlib import Path

    from xllm.python_v2.platforms.musa.ops.tilelang.gated_delta_net import (
        _GDN_PREFILL_RAW_PATTERN,
        _GDN_PREFILL_SYNC_STMT,
        _GDN_PREFILL_WAR_PATTERN,
        _has_adjacent_sync,
        _inject_sync_before,
    )

    dummy_path = Path("<test>")
    variants = (
        "    T.lma_wait()\n    T.gemm(\n        pa_shared[i_s % 2, :, :],\n        v_shared,\n        uv_fragment,\n    )\n",
        "    T.lma_wait()\n    T.gemm(pa_shared[i_s % 2, :, :],\n        v_shared, uv_fragment)\n",
        "    T.lma_wait()\n    T.gemm(pa_shared[i_s % 2, :, :], v_shared, uv_fragment, clear_accum=True)\n",
    )
    for src in variants:
        patched, did_patch = _inject_sync_before(src, _GDN_PREFILL_RAW_PATTERN, "RAW", dummy_path, "0")
        assert did_patch is True
        m = _GDN_PREFILL_RAW_PATTERN.search(patched)
        assert m is not None
        assert _has_adjacent_sync(patched, m.start(), exact_stmt=_GDN_PREFILL_SYNC_STMT)

    # Comments and other-warpgroup barriers must NOT be mistaken for an existing 128-thread sync.
    tricky = (
        "    T.sync_threads(0, 512)\n"
        "    # T.sync_threads(3, 128) was here\n"
        "    T.gemm(pa_shared[i_s % 2, :, :], v_shared, uv_fragment)\n"
        "    T.warpgroup_wait(0)\n"
        "    # T.sync_threads(3, 128)\n"
        "    for j_s, j_v in T.Parallel(block_S, DV):\n"
        "        v_shared[j_s, perm_dv(j_v)] = uv_fragment[j_s, j_v]\n"
    )
    patched, raw_p = _inject_sync_before(tricky, _GDN_PREFILL_RAW_PATTERN, "RAW", dummy_path, "0")
    patched, war_p = _inject_sync_before(patched, _GDN_PREFILL_WAR_PATTERN, "WAR", dummy_path, "0")
    assert raw_p is True and war_p is True

    # A real immediately-preceding 128-thread sync (even with a trailing comment) is recognized.
    already = (
        "    T.sync_threads(2, 128)  # upstream fix\n"
        "    # Vd = Ag @ W\n"
        "    T.gemm(pa_shared[i_s % 2, :, :], v_shared, uv_fragment)\n"
    )
    _, raw_p2 = _inject_sync_before(already, _GDN_PREFILL_RAW_PATTERN, "RAW", dummy_path, "0")
    assert raw_p2 is False


def test_musa_graph_speculative_buckets_and_dp_sync_policy() -> None:
    from xllm.python_v2.platforms.musa.runners.musa_graph import (
        _requires_dp_sync,
        decode_graph_capture_sizes,
    )

    spec_cfg = {"max_seqs_per_batch": 32, "dp_size": 1, "max_tokens_per_batch": 256}
    expected_reqs = (*range(1, 17), *range(18, 33, 2))
    assert decode_graph_capture_sizes(spec_cfg, 4) == tuple(r * 4 for r in expected_reqs)

    assert _requires_dp_sync({"dp_size": 1}) is False
    assert _requires_dp_sync({"dp_size": 2}) is False
    assert _requires_dp_sync({"dp_size": 2, "ep_size": 2}) is True
    assert _requires_dp_sync({"dp_size": 2, "n_routed_experts": 64}) is True
    assert _requires_dp_sync({"dp_size": 2, "enable_eplb": True}) is True
    assert _requires_dp_sync({"dp_size": 2, "has_mapping_data": True}) is True


def test_paged_attention_update_persistent_validates_lengths_and_avoids_retention() -> None:
    import gc
    import weakref

    import torch

    from xllm.python_v2.model_executor.input_batch import InputBatch
    from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import (
        PagedAttentionMetadataBuilder,
    )
    from xllm.python_v2.platforms.musa.ops.cache import LayerCache

    builder = PagedAttentionMetadataBuilder.from_config(
        {
            "n_layers": 1,
            "layer_types": ("full_attention",),
            "n_kv_heads": 2,
            "n_heads": 4,
            "head_dim": 64,
            "tp_size": 1,
            "query_width": 1,
            "max_position_embeddings": 64,
        }
    )
    assert builder is not None
    key = torch.zeros((16, 4, 2, 64), dtype=torch.bfloat16)
    builder.bind_kv_caches([LayerCache(key=key, value=key.clone())])

    batch = InputBatch(
        input_ids=torch.zeros(1, dtype=torch.int64),
        positions=torch.tensor([7], dtype=torch.int64),
        num_reqs=1,
        num_tokens=1,
        num_scheduled_tokens=(1,),
        num_computed_tokens=(7,),
        query_start_loc=(0, 1),
        is_prefilling=(False,),
        num_tokens_after_padding=1,
    )
    valid_view = AttentionMetadataView(
        slot_mapping=torch.tensor([24], dtype=torch.int32),
        block_table=torch.tensor([[1, 6]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([8], dtype=torch.int32),
        linear_state_indices=None,
        q_cu_seq_lens=torch.tensor([0, 1], dtype=torch.int32),
        kv_seq_lens_host_values=(8,),
    )
    persistent = builder.allocate_persistent(batch, valid_view)
    builder.update_persistent(persistent, batch, valid_view)
    assert persistent.block_table is not None
    assert persistent.block_table[0, :2].tolist() == [1, 6]

    short_table_view = AttentionMetadataView(
        slot_mapping=torch.tensor([12], dtype=torch.int32),
        block_table=torch.tensor([[3]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([8], dtype=torch.int32),
        linear_state_indices=None,
        q_cu_seq_lens=torch.tensor([0, 1], dtype=torch.int32),
        kv_seq_lens_host_values=(8,),
    )
    with pytest.raises(ValueError, match="does not cover the KV lengths"):
        builder.update_persistent(persistent, batch, short_table_view)
    assert persistent.block_table[0, :2].tolist() == [1, 6]

    for bad_kv in ((0,), (65,)):
        bad_len_view = AttentionMetadataView(
            slot_mapping=torch.tensor([12], dtype=torch.int32),
            block_table=torch.tensor([[1, 6]], dtype=torch.int32),
            kv_seq_lens=torch.tensor(bad_kv, dtype=torch.int32),
            linear_state_indices=None,
            q_cu_seq_lens=torch.tensor([0, 1], dtype=torch.int32),
            kv_seq_lens_host_values=bad_kv,
        )
        with pytest.raises(ValueError, match="KV lengths must contain"):
            builder.update_persistent(persistent, batch, bad_len_view)
    assert persistent.block_table[0, :2].tolist() == [1, 6]

    del persistent
    refs = []
    for _ in range(10):
        meta = builder.allocate_persistent(batch, valid_view)
        builder.update_persistent(meta, batch, valid_view)
        assert meta.block_table is not None
        refs.append(weakref.ref(meta.block_table))
        del meta
    gc.collect()
    assert sum(ref() is not None for ref in refs) == 0


def test_gdn_verify_persistent_supports_separate_rw_after_shared_warmup() -> None:
    import torch

    from xllm.python_v2.model_executor.input_batch import InputBatch
    from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
    from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadataBuilder
    from xllm.python_v2.platforms.musa.ops.cache import LayerCache

    width = 4
    builder = GdnMetadataBuilder((0,), conv_dim=12, value_heads=2, key_dim=2, value_dim=2, query_width=width)
    conv = torch.zeros((4, 3 + width - 1, 12), dtype=torch.bfloat16)
    ssm = torch.zeros((4 * width, 2, 2, 2), dtype=torch.float32)
    builder.bind_kv_caches([LayerCache(conv=conv, ssm=ssm)])

    batch = InputBatch(
        input_ids=torch.zeros(width, dtype=torch.int64),
        positions=torch.arange(width, dtype=torch.int64),
        num_reqs=1,
        num_tokens=width,
        num_scheduled_tokens=(width,),
        num_computed_tokens=(0,),
        query_start_loc=(0, width),
        is_prefilling=(False,),
        num_tokens_after_padding=width,
    )
    shared_slot = torch.tensor([1], dtype=torch.int32)
    warmup_view = AttentionMetadataView(
        slot_mapping=torch.arange(width, dtype=torch.int32),
        block_table=None,
        kv_seq_lens=None,
        linear_state_indices=shared_slot,
        linear_state_read_indices=shared_slot,
        linear_state_write_indices=shared_slot,
        num_accepted_tokens=torch.tensor([2], dtype=torch.int32),
        is_spec_verify=True,
    )
    persistent = builder.allocate_persistent(batch, warmup_view)
    assert persistent.read_state_indices.data_ptr() != persistent.write_state_indices.data_ptr()

    replay_view = AttentionMetadataView(
        slot_mapping=torch.arange(width, dtype=torch.int32),
        block_table=None,
        kv_seq_lens=None,
        linear_state_indices=None,
        linear_state_read_indices=torch.tensor([1], dtype=torch.int32),
        linear_state_write_indices=torch.tensor([2], dtype=torch.int32),
        num_accepted_tokens=torch.tensor([3], dtype=torch.int32),
        is_spec_verify=True,
    )
    builder.update_persistent(persistent, batch, replay_view)
    assert persistent.read_state_indices.tolist() == [1]
    assert persistent.write_state_indices.tolist() == [2]
    assert persistent.checkpoint_read_indices.tolist() == [6]
    assert persistent.conv_state_indices.tolist() == [2]


def test_gdn_bind_kv_caches_rejects_mismatched_devices_across_layers() -> None:
    import torch

    from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadataBuilder
    from xllm.python_v2.platforms.musa.ops.cache import LayerCache

    builder = GdnMetadataBuilder((0, 1), conv_dim=12, value_heads=2, key_dim=2, value_dim=2, query_width=1)
    cache_cpu = LayerCache(
        conv=torch.zeros((2, 3, 12), dtype=torch.bfloat16, device="cpu"),
        ssm=torch.zeros((2, 2, 2, 2), dtype=torch.float32, device="cpu"),
    )
    cache_meta = LayerCache(
        conv=torch.zeros((2, 3, 12), dtype=torch.bfloat16, device="meta"),
        ssm=torch.zeros((2, 2, 2, 2), dtype=torch.float32, device="meta"),
    )
    with pytest.raises(ValueError, match="same device across layers"):
        builder.bind_kv_caches([cache_cpu, cache_meta])
