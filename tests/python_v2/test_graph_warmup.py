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
