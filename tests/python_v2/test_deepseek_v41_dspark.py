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
"""DSpark draft contract for the DSV4.1 python_v2 route."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.execution_metadatas.dspark_swa_metadata import DsparkSwaMetadataBuilder
from xllm.python_v2.platforms.musa.models.speculative import deepseek_v41_dspark as dspark
from xllm.python_v2.platforms.musa.pipelines.dspark_pipeline import DsparkDraftStage

_BASE = {
    "hidden_size": 256,
    "n_layers": 1,
    "n_heads": 4,
    "o_groups": 4,
    "o_lora_rank": 32,
    "head_dim": 64,
    "vocab_size": 32,
    "dspark_n_routed_experts": 8,
    "dspark_markov_rank": 8,
    "moe_intermediate_size": 128,
    "q_lora_rank": 64,
    "kv_lora_rank": 64,
    "proposal_width": 3,
    "n_draft_layers": 1,
}


def _config(**overrides: object) -> dspark.DeepseekV41DsparkConfig:
    payload = dict(_BASE)
    payload.update(overrides)
    cfg = dspark.DeepseekV41DsparkConfig.from_dict(payload)
    cfg.validate()
    return cfg


def test_proposal_width_drives_the_query_width() -> None:
    assert _config().proposal_width == 3


@pytest.mark.parametrize("width", [0, 6])
def test_rejects_out_of_range_proposal_width(width: int) -> None:
    with pytest.raises(ValueError, match="proposal width"):
        _config(proposal_width=width)


def test_rejects_zero_draft_layers() -> None:
    with pytest.raises(ValueError, match="draft layer"):
        _config(n_draft_layers=0)


def test_draft_model_exposes_the_query_width() -> None:
    model = dspark.DeepseekV41DsparkForCausalLM(_BASE, dtype=torch.bfloat16, device="cpu")
    assert model.draft_query_width == 3


def test_load_weights_uses_model_tp_rank_and_size() -> None:
    config = {**_BASE, "n_heads": 8, "o_groups": 8, "tp_size": 8, "tp_rank": 3}
    model = dspark.DeepseekV41DsparkForCausalLM(config, dtype=torch.bfloat16, device="cpu")
    embedding = torch.arange(32 * 256, dtype=torch.bfloat16).reshape(32, 256)
    with pytest.raises(KeyError, match="main_proj"):
        model.load_weights([{"embed.weight": embedding}])
    torch.testing.assert_close(model.model.embed_tokens.weight, embedding[:, 96:128])


def test_forward_rejects_misaligned_token_and_position_rows() -> None:
    model = dspark.DeepseekV41DsparkForCausalLM(_BASE, dtype=torch.bfloat16, device="cpu")
    with pytest.raises(ValueError, match="token and position vectors"):
        model.forward(torch.zeros(4, dtype=torch.int64), torch.zeros(3, dtype=torch.int64))


def test_uses_only_draft_swa_and_keeps_context_per_request(monkeypatch: pytest.MonkeyPatch) -> None:
    model = dspark.DeepseekV41DsparkForCausalLM(_BASE, device="cpu")
    cfg = model.cfg
    tokens = torch.arange(6, dtype=torch.int32)
    positions = torch.tensor([41, 42, 43, 315, 316, 317], dtype=torch.int32)
    batch = InputBatch(tokens, positions, 2, 6, (3, 3), (41, 315), (0, 3, 6), (False, False), 6)
    cache = torch.zeros(4, 128, 1, cfg.head_dim, dtype=torch.bfloat16)
    slots = (None,) * 5 + (cache,) + (None,) * 6
    table = torch.tensor([[2], [1]], dtype=torch.int32)
    builder = DsparkSwaMetadataBuilder(cfg)
    builder.bind_kv_caches((slots,))
    metadata = builder.build(
        batch,
        SimpleNamespace(
            slot_mapping=tokens,
            use_dflash_proposal_attention=True,
            multi_block_tables=(table,),
        ),
    )
    assert metadata.caches[0].data_ptr() == cache.data_ptr()
    assert metadata.block_table is table
    assert metadata.query_width == 3
    assert metadata.previous_contexts.tolist() == [41, 315]

    expected_hidden = torch.randn(6, cfg.hidden_size, dtype=torch.bfloat16)

    def forward(
        input_ids: torch.Tensor,
        pos: torch.Tensor,
        step_metadata: dspark.DsparkSwaMetadata,
    ) -> torch.Tensor:
        assert input_ids is tokens and pos is positions and step_metadata is metadata
        return expected_hidden

    monkeypatch.setattr(model, "_loaded", True)
    monkeypatch.setattr(model.model, "forward", forward)
    with set_forward_context(ForwardContext({dspark.DsparkSwaMetadata: metadata})):
        output = DsparkDraftStage(model)(tokens, positions)

    assert output.hidden_states is expected_hidden
    assert output.draft_proposal is None


def test_long_context_commit_uses_latest_value_for_duplicate_slots() -> None:
    cache = torch.zeros((2, 4, 1), dtype=torch.bfloat16)
    slots = torch.tensor([1, 5, 1, -1, 8] * 104, dtype=torch.int32)
    values = torch.arange(slots.numel(), dtype=torch.bfloat16)[:, None]
    dspark._commit_context(cache, slots, values)
    expected = torch.zeros(8, dtype=values.dtype)
    expected[1] = values[-3, 0]
    expected[5] = values[-4, 0]
    torch.testing.assert_close(cache.flatten(), expected)


def test_draft_dense_weight_uses_checkpoint_scale_before_tp_slice() -> None:
    weight = torch.ones((32, 64), dtype=torch.float8_e4m3fn)
    scale = torch.tensor([[127, 128]], dtype=torch.uint8)
    shards = ({"mtp.0.main_proj.weight": weight.view(torch.uint8)}, {"mtp.0.main_proj.scale": scale})
    destination = torch.empty(32, 32, dtype=torch.bfloat16)
    dspark._DraftWeightLoader(shards, rank=1, world=2).copy_dense(destination, "mtp.0.main_proj", shard_dim=1)
    torch.testing.assert_close(destination, torch.full_like(destination, 2))


def test_p03_dspark_draft_stage_routes_fused_tree_proposal() -> None:
    expected_tree = torch.arange(16, dtype=torch.int64).view(2, 8)

    class _FakeFusedDraft(torch.nn.Module):
        draft_query_width = 5

        def can_propose_tree_fused(self, input_ids: torch.Tensor, metadata: dspark.DsparkSwaMetadata) -> bool:
            del input_ids
            return metadata.tree_verify

        def forward_tree_2b(
            self, input_ids: torch.Tensor, positions: torch.Tensor, metadata: dspark.DsparkSwaMetadata
        ) -> torch.Tensor:
            del input_ids, positions, metadata
            return expected_tree

        def forward(
            self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
        ) -> torch.Tensor:
            del positions, input_embedding
            return torch.zeros((input_ids.numel(), 16), dtype=torch.bfloat16)

    tokens = torch.arange(10, dtype=torch.int64)
    positions = torch.arange(10, dtype=torch.int64)
    meta_tree = dspark.DsparkSwaMetadata((), torch.zeros((2, 4), dtype=torch.int64), torch.zeros(2), 5, True)
    meta_plain = dspark.DsparkSwaMetadata((), torch.zeros((2, 4), dtype=torch.int64), torch.zeros(2), 5, False)
    stage = DsparkDraftStage(_FakeFusedDraft())
    with set_forward_context(ForwardContext({dspark.DsparkSwaMetadata: meta_tree})):
        out_tree = stage(tokens, positions)
    assert out_tree.draft_proposal is not None
    assert out_tree.draft_proposal.tree_verify is True
    expected_draft = torch.tensor([[0, 1, 2, 5, 6], [8, 9, 10, 13, 14]], dtype=torch.int64)
    expected_pos = torch.tensor([0, 1, 2, 3, 2, 3, 5, 6, 7, 8, 7, 8], dtype=torch.int64)
    torch.testing.assert_close(out_tree.draft_proposal.token_ids, expected_draft)
    assert out_tree.draft_proposal.verify_positions is not None
    torch.testing.assert_close(out_tree.draft_proposal.verify_positions, expected_pos)
    assert out_tree.hidden_states is None
    with set_forward_context(ForwardContext({dspark.DsparkSwaMetadata: meta_plain})):
        out_plain = stage(tokens, positions)
    assert out_plain.draft_proposal is None
    assert out_plain.hidden_states is not None and out_plain.hidden_states.shape == (10, 16)


def test_dspark_draft_stage_full_suffix_hit_skips_model_forward() -> None:
    class _ForbiddenFusedDraft(torch.nn.Module):
        draft_query_width = 5

        def can_propose_tree_fused(self, input_ids: torch.Tensor, metadata: dspark.DsparkSwaMetadata) -> bool:
            del input_ids, metadata
            raise AssertionError("full suffix hit must skip model proposal")

        def forward_tree_2b(
            self, input_ids: torch.Tensor, positions: torch.Tensor, metadata: dspark.DsparkSwaMetadata
        ) -> torch.Tensor:
            del input_ids, positions, metadata
            raise AssertionError("full suffix hit must not invoke forward_tree_2b")

        def forward(
            self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
        ) -> torch.Tensor:
            del input_ids, positions, input_embedding
            raise AssertionError("full suffix hit must not invoke forward")

    tokens = torch.arange(10, dtype=torch.int64)
    positions = torch.arange(10, dtype=torch.int64)
    suffix = (11, 12, 13, 14, 15, 21, 22, 23, 24, 25)
    meta = dspark.DsparkSwaMetadata(
        (),
        torch.zeros((2, 4), dtype=torch.int64),
        torch.zeros(2),
        5,
        tree_verify=True,
        suffix_draft_tokens=suffix,
    )
    out = None
    with set_forward_context(ForwardContext({dspark.DsparkSwaMetadata: meta})):
        out = DsparkDraftStage(_ForbiddenFusedDraft())(tokens, positions)
    assert out.draft_proposal is not None
    assert out.draft_proposal.tree_verify is True
    assert out.draft_proposal.verify_positions is None
    torch.testing.assert_close(
        out.draft_proposal.token_ids,
        torch.tensor([[11, 12, 13, 14, 15], [21, 22, 23, 24, 25]], dtype=torch.int64),
    )


def test_dspark_draft_stage_partial_suffix_rescue_and_warmup_zero_flags() -> None:
    raw_tree = torch.tensor([[10, 11, 12, 13, 14, 50, 51, 3]], dtype=torch.int64)

    class _FakeDraft(torch.nn.Module):
        draft_query_width = 5

        def can_propose_tree_fused(self, input_ids: torch.Tensor, metadata: dspark.DsparkSwaMetadata) -> bool:
            del input_ids
            return metadata.tree_verify

        def forward_tree_2b(
            self, input_ids: torch.Tensor, positions: torch.Tensor, metadata: dspark.DsparkSwaMetadata
        ) -> torch.Tensor:
            del input_ids, positions, metadata
            return raw_tree

        def forward(
            self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
        ) -> torch.Tensor:
            del positions, input_embedding
            return torch.zeros((input_ids.numel(), 16), dtype=torch.bfloat16)

    tokens = torch.arange(5, dtype=torch.int64)
    positions = torch.tensor([20, 21, 22, 23, 24], dtype=torch.int64)
    stage = DsparkDraftStage(_FakeDraft())
    meta_partial = dspark.DsparkSwaMetadata(
        (),
        torch.zeros((1, 4), dtype=torch.int64),
        torch.zeros(1),
        5,
        tree_verify=True,
        suffix_draft_tokens=(99, 98, -1, -1, -1),
        is_graph_warmup=False,
    )
    with set_forward_context(ForwardContext({dspark.DsparkSwaMetadata: meta_partial})):
        out_partial = stage(tokens, positions)
    assert out_partial.draft_proposal is not None
    torch.testing.assert_close(out_partial.draft_proposal.token_ids, torch.tensor([[99, 98, 12, 10, 11]]))
    assert out_partial.draft_proposal.verify_positions is not None
    torch.testing.assert_close(
        out_partial.draft_proposal.verify_positions,
        torch.tensor([20, 21, 22, 23, 21, 22], dtype=torch.int64),
    )

    meta_warmup = dspark.DsparkSwaMetadata(
        (),
        torch.zeros((1, 4), dtype=torch.int64),
        torch.zeros(1),
        5,
        tree_verify=True,
        suffix_draft_tokens=(99, 98, 97, 96, 95),
        is_graph_warmup=True,
    )
    with set_forward_context(ForwardContext({dspark.DsparkSwaMetadata: meta_warmup})):
        out_warmup = stage(tokens, positions)
    assert out_warmup.draft_proposal is not None
    torch.testing.assert_close(out_warmup.draft_proposal.token_ids, torch.tensor([[10, 11, 12, 13, 14]]))
    assert out_warmup.draft_proposal.verify_positions is not None
    torch.testing.assert_close(
        out_warmup.draft_proposal.verify_positions,
        torch.tensor([20, 21, 22, 23, 24, 25], dtype=torch.int64),
    )


def test_p1f_write_context_kv_accepts_presliced_tp8_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    assert [
        dspark._wctx_bucket_rows(rows, 256)
        for rows in (51, 64, 65, 96, 97, 128, 129, 144, 160, 161, 192, 193, 256)
    ] == [64, 64, 96, 96, 128, 128, 160, 160, 160, 192, 192, 256, 256]

    cfg = _config(hidden_size=16, n_heads=8, o_groups=8, target_layer_ids=(0, 1, 2, 3), tp_size=8, tp_rank=2)
    model = dspark.DeepseekV41DsparkModel(cfg, torch.device("cpu"), "")
    model._w5t_tp8_wctx = True
    k_loc = model.main_projection.in_features // 8
    model._main_proj_shard = model.main_projection.weight.narrow(1, cfg.tp_rank * k_loc, k_loc).contiguous()
    recorded: list[tuple[int, int]] = []

    def _fake_fast_wctx(
        cap_in: torch.Tensor, pos_in: torch.Tensor, sl_in: torch.Tensor, swa_caches: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        del pos_in, sl_in, swa_caches
        recorded.append((cap_in.size(0), cap_in.size(1)))
        return torch.zeros((cap_in.size(0), cfg.hidden_size), dtype=cap_in.dtype)

    monkeypatch.setattr(model, "_run_fast_wctx", _fake_fast_wctx)
    cache = torch.zeros((2, 4, cfg.head_dim), dtype=torch.bfloat16)
    caches = [(None,) * 5 + (cache,) + (None,) * 6 for _ in range(cfg.n_draft_layers)]
    out = model.write_context_kv(
        torch.zeros((3, k_loc), dtype=torch.bfloat16), torch.arange(3), torch.arange(3), caches, None
    )
    assert out.shape == (3, cfg.hidden_size)
    assert recorded == [(3, k_loc)]
    with pytest.raises(ValueError, match="accepted-context"):
        model.write_context_kv(
            torch.zeros((3, k_loc + 1), dtype=torch.bfloat16), torch.arange(3), torch.arange(3), caches, None
        )

    def _fake_hidden(rows: int, width: int) -> SimpleNamespace:
        return SimpleNamespace(ndim=2, dtype=torch.bfloat16, device=SimpleNamespace(type="musa"), size=lambda dim: (rows, width)[dim])

    model._wctx_graph_enabled = model._w6s_fast_wctx = True
    model._kv3_weight = object()

    def _fail_capture(*args: object, **kwargs: object) -> object:
        raise AssertionError("presliced TP8 rows above 384 must use eager WCTX")

    monkeypatch.setattr(model, "_capture_wctx_bucket", _fail_capture)
    model.write_context_kv(_fake_hidden(385, k_loc), torch.arange(385), torch.arange(385), caches, None)
    assert recorded[-1] == (385, k_loc)

    # F9: positive graph-capture boundary assertions fail if _WCTX_LOCAL_CAP_LIMIT
    # reverts to 96 or _wctx_graph_max_rows reverts to 128.
    captured_buckets: list[int] = []

    class _DummyGraphEntry:
        def __init__(self, bucket_rows: int, cache_tuple: tuple[torch.Tensor, ...]) -> None:
            self.caches = cache_tuple
            self.graph = SimpleNamespace(replay=lambda: None)
            self.output = torch.zeros((bucket_rows, cfg.hidden_size), dtype=torch.bfloat16)

    def _fake_capture(
        bucket_rows: int,
        _h: object,
        _p: object,
        _s: object,
        swa_caches: tuple[torch.Tensor, ...],
        *,
        copy_live_inputs: bool = False,
    ) -> _DummyGraphEntry:
        del copy_live_inputs
        captured_buckets.append(bucket_rows)
        return _DummyGraphEntry(bucket_rows, swa_caches)

    monkeypatch.setattr(model, "_capture_wctx_bucket", _fake_capture)
    monkeypatch.setattr(torch, "musa", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False)
    for rows, expected_bucket in ((144, 160), (256, 256)):
        captured_buckets.clear()
        out_cap = model.write_context_kv(_fake_hidden(rows, k_loc), torch.arange(rows), torch.arange(rows), caches, None)
        assert captured_buckets == [expected_bucket]
        assert out_cap.shape == (rows, cfg.hidden_size)

    monkeypatch.setattr(model, "_capture_wctx_bucket", _fail_capture)
    model._wctx_graphs = SimpleNamespace(get=recorded.append)
    with pytest.raises(AssertionError):
        model.write_context_kv(
            _fake_hidden(3, model.main_projection.in_features), torch.arange(3), torch.arange(3), caches, None
        )
    assert recorded[-1] == (6, model.main_projection.in_features, torch.bfloat16, torch.int64, torch.int64)


def test_p1f_dspark_metadata_accepts_raw_fast_qprep_metadata() -> None:
    from types import SimpleNamespace

    cfg = _config(proposal_width=5, window_size=8)
    swa_table = torch.zeros((1, 2), dtype=torch.int64)
    raw_meta = SimpleNamespace(
        slot_mapping=torch.arange(1, dtype=torch.int64),
        multi_block_tables=(swa_table,),
        use_dflash_proposal_attention=True,
        dsv41_tree_verify=True,
    )
    builder = DsparkSwaMetadataBuilder(cfg)
    cache = torch.zeros((2, 4, cfg.head_dim), dtype=torch.bfloat16)
    builder.bind_kv_caches([(None,) * 5 + (cache,) + (None,) * 6])
    batch = InputBatch(
        num_reqs=1,
        num_tokens=5,
        input_ids=torch.arange(5, dtype=torch.int64),
        positions=torch.arange(5, dtype=torch.int64),
        num_scheduled_tokens=(5,),
        query_start_loc=(0, 5),
        num_computed_tokens=(0,),
        is_prefilling=(False,),
        num_tokens_after_padding=5,
    )
    built = builder.build(batch, raw_meta)
    assert built.tree_verify is True
    assert built.block_table.shape == (1, 2)
    with pytest.raises(NotImplementedError, match="DCP"):
        builder.build(batch, SimpleNamespace(use_dflash_proposal_attention=True, has_kv_shard=True))


def test_layer_events_record_after_attention_once_for_real_and_stub_layers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from xllm.python_v2.platforms.musa.models import deepseek_v41 as dsv41

    events: list[str] = []

    def _fake_record(layer_id: int) -> None:
        events.append(f"event:{layer_id}")

    monkeypatch.setattr(dsv41, "record_layer_event", _fake_record)

    layer = object.__new__(dsv41.DeepseekV41DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.layer_id = 3
    layer._wmma_max_rows = 0
    layer._mhc_meta_overlap = False
    layer._tail_norm = False
    layer._use_fused_ar_mhc = False
    layer._fused_ar_max_m = 0
    layer._tail_fast_mhc_max_rows = 0
    layer.hc_attn_fn = layer.hc_attn_scale = layer.hc_attn_base = layer.hc_attn_bf16 = layer.hc_attn_wmma = None
    layer.hc_ffn_fn = layer.hc_ffn_scale = layer.hc_ffn_base = layer.hc_ffn_bf16 = layer.hc_ffn_wmma = None
    layer._hc_metadata = lambda hidden, *args, **kwargs: (
        torch.ones((hidden.size(0), 1)),
        torch.ones((hidden.size(0), 1)),
        torch.zeros((hidden.size(0), 1, 1)),
    )
    layer.input_norm = lambda value: value
    layer.ffn_norm = lambda value: value
    def _attention(value, *args, **kwargs):
        del args, kwargs
        events.append("attention")
        return value

    _attention.compress_ratio = 0
    layer.attention = _attention

    class _StopAfterPost(RuntimeError):
        pass

    def _stop_post(value, hidden, *args, **kwargs):
        del value, hidden, args, kwargs
        events.append("post")
        raise _StopAfterPost

    layer._post = _stop_post
    state = SimpleNamespace(
        is_spec_verify=False,
        shard=None,
        query_lengths=(2,),
        verify=None,
        tree=None,
    )
    with pytest.raises(_StopAfterPost):
        dsv41.DeepseekV41DecoderLayer._forward_layer(
            layer,
            torch.zeros((2, 1, 4)),
            torch.ones((2, 1)),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros((2, 4)),
            state,
            0,
            record_after_attn=True,
        )
    assert events == ["attention", "event:3", "post"]

    layer._post = lambda value, hidden, *args, **kwargs: hidden
    layer.moe = lambda value, *args, **kwargs: value
    events.clear()

    def _run_model(model_layer: object) -> None:
        model = object.__new__(dsv41.DeepseekV41Model)
        torch.nn.Module.__init__(model)
        model.cfg = SimpleNamespace(hc_mult=1, engram_layer_ids=(), layers_to_capture=())
        model.layers = [model_layer]
        model.engram = None
        model.norm = lambda value: value
        model._partition_end = 0
        model._replay_layer = -1
        model._mk_late_l39_last1 = False
        model._mk_late_cross_layer_norm = False
        dsv41.DeepseekV41Model.forward(
            model,
            torch.zeros(2, dtype=torch.int64),
            torch.arange(2, dtype=torch.int64),
            (torch.zeros((2, 1)), torch.zeros((2, 1))),
            torch.zeros((2, 4)),
            -1,
        )

    monkeypatch.setattr(
        dsv41,
        "get_execution_context",
        lambda cls: state if cls is dsv41.DeepseekV41AttentionStep else None,
    )
    _run_model(layer)
    assert events == ["attention", "event:3"]

    events.clear()
    stub = SimpleNamespace(
        attention=SimpleNamespace(compress_ratio=0),
        _forward_layer=lambda hidden, carried_pre, *args, **kwargs: (hidden, carried_pre, None),
    )
    _run_model(stub)
    assert events == ["event:0"]


def test_dspark_pd_prefill_disables_wctx_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[bool] = []

    class _FakeDraftModel(torch.nn.Module):
        def __init__(
            self,
            cfg: object,
            device: torch.device,
            sparse_path: str,
            *,
            enable_wctx_graph: bool = True,
        ) -> None:
            super().__init__()
            captured.append(enable_wctx_graph)
            self._wctx_graph_enabled = device.type == "musa" and enable_wctx_graph

    monkeypatch.setattr(dspark, "DeepseekV41DsparkModel", _FakeDraftModel)
    base_cfg = {**_BASE, "dtype": "bfloat16"}
    dspark.DeepseekV41DsparkForCausalLM(
        {**base_cfg, "enable_disagg_pd": True, "instance_role": "PREFILL"}, device="cpu"
    )
    dspark.DeepseekV41DsparkForCausalLM(
        {**base_cfg, "enable_disagg_pd": True, "instance_role": "DECODE"}, device="cpu"
    )
    assert captured == [False, True]


def test_dspark_draft_stage_depth1_rescue_mixed_batch_and_bad_shape() -> None:
    raw_tree = torch.tensor(
        [
            [10, 11, 12, 13, 14, 50, 51, 3],
            [20, 21, 22, 23, 24, 60, 61, 0],
        ],
        dtype=torch.int64,
    )

    class _FakeDraft(torch.nn.Module):
        draft_query_width = 5

        def __init__(self, output: torch.Tensor) -> None:
            super().__init__()
            self._output = output

        def can_propose_tree_fused(self, input_ids: torch.Tensor, metadata: dspark.DsparkSwaMetadata) -> bool:
            del input_ids
            return metadata.tree_verify

        def forward_tree_2b(
            self, input_ids: torch.Tensor, positions: torch.Tensor, metadata: dspark.DsparkSwaMetadata
        ) -> torch.Tensor:
            del input_ids, positions, metadata
            return self._output

        def forward(
            self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
        ) -> torch.Tensor:
            del positions, input_embedding
            return torch.zeros((input_ids.numel(), 16), dtype=torch.bfloat16)

    tokens = torch.arange(10, dtype=torch.int64)
    positions = torch.tensor([20, 21, 22, 23, 24, 30, 31, 32, 33, 34], dtype=torch.int64)
    stage = DsparkDraftStage(_FakeDraft(raw_tree))
    # Row 0: full suffix hit (mode=2). Row 1: od[0]==ds[0] and od[1]!=ds[1] (depth-1 rescue, mode=1).
    meta_mixed = dspark.DsparkSwaMetadata(
        (),
        torch.zeros((2, 4), dtype=torch.int64),
        torch.zeros(2),
        5,
        tree_verify=True,
        suffix_draft_tokens=(91, 92, 93, 94, 95, 20, 98, -1, -1, -1),
        is_graph_warmup=False,
    )
    with set_forward_context(ForwardContext({dspark.DsparkSwaMetadata: meta_mixed})):
        out_mixed = stage(tokens, positions)
    assert out_mixed.draft_proposal is not None
    torch.testing.assert_close(
        out_mixed.draft_proposal.token_ids,
        torch.tensor([[91, 92, 93, 94, 95], [20, 98, 22, 21, 22]], dtype=torch.int64),
    )
    assert out_mixed.draft_proposal.verify_positions is not None
    torch.testing.assert_close(
        out_mixed.draft_proposal.verify_positions,
        torch.tensor([20, 21, 22, 23, 24, 25, 30, 31, 32, 33, 32, 33], dtype=torch.int64),
    )

    # Bad k_stride / rows_with_hit == 0 must ignore suffix safely and fall back to model tree.
    meta_bad_suffix = dspark.DsparkSwaMetadata(
        (),
        torch.zeros((2, 4), dtype=torch.int64),
        torch.zeros(2),
        5,
        tree_verify=True,
        suffix_draft_tokens=(1, 2, 3),
        is_graph_warmup=False,
    )
    with set_forward_context(ForwardContext({dspark.DsparkSwaMetadata: meta_bad_suffix})):
        out_fallback = stage(tokens, positions)
    assert out_fallback.draft_proposal is not None
    torch.testing.assert_close(
        out_fallback.draft_proposal.token_ids,
        torch.tensor([[10, 11, 12, 50, 51], [20, 21, 22, 23, 24]], dtype=torch.int64),
    )

    bad_stage = DsparkDraftStage(_FakeDraft(torch.zeros((2, 7), dtype=torch.int64)))
    with (
        set_forward_context(ForwardContext({dspark.DsparkSwaMetadata: meta_bad_suffix})),
        pytest.raises(ValueError, match=r"\[B, 8\]"),
    ):
        bad_stage(tokens, positions)


def test_dspark_swa_metadata_gates_probabilistic_fused_linear_draft() -> None:
    from types import SimpleNamespace

    cfg = _config(proposal_width=5, window_size=8)
    swa_table = torch.zeros((1, 2), dtype=torch.int64)
    raw_meta = SimpleNamespace(
        slot_mapping=torch.arange(1, dtype=torch.int64),
        multi_block_tables=(swa_table,),
        use_dflash_proposal_attention=True,
    )
    builder = DsparkSwaMetadataBuilder(cfg)
    cache = torch.zeros((2, 4, cfg.head_dim), dtype=torch.bfloat16)
    builder.bind_kv_caches([(None,) * 5 + (cache,) + (None,) * 6])

    def _build(sampling: object) -> dspark.DsparkSwaMetadata:
        batch = InputBatch(
            num_reqs=1,
            num_tokens=5,
            input_ids=torch.arange(5, dtype=torch.int64),
            positions=torch.arange(5, dtype=torch.int64),
            num_scheduled_tokens=(5,),
            query_start_loc=(0, 5),
            num_computed_tokens=(0,),
            is_prefilling=(False,),
            num_tokens_after_padding=5,
            sampling=sampling,
        )
        return builder.build(batch, raw_meta)

    prob_greedy = _build(
        SimpleNamespace(
            allow_tree_proposal=False,
            return_draft_logits=False,
            enable_probabilistic_draft=True,
        )
    )
    assert prob_greedy.fused_linear_draft is False

    non_prob_greedy = _build(
        SimpleNamespace(
            allow_tree_proposal=False,
            return_draft_logits=False,
            enable_probabilistic_draft=False,
        )
    )
    assert non_prob_greedy.fused_linear_draft is True

    tree_meta = _build(
        SimpleNamespace(
            allow_tree_proposal=True,
            return_draft_logits=False,
            enable_probabilistic_draft=False,
        )
    )
    assert tree_meta.tree_verify is True
    assert tree_meta.fused_linear_draft is False


def test_dsv41_cpu_verify_reference_bounds_and_mrope_positions() -> None:
    from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops

    # F10 + F11: Q=10, K=9, pb=p0+2 takes depth-1 (not tree3b) and default tree_2l_override=-1 works.
    draft_10 = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 77, 88]], dtype=torch.int64)
    sparse_ids_10 = torch.full((1, 10, 1), -1, dtype=torch.int32)
    sparse_ids_10[0, :, 0] = torch.tensor([50, 51, 52, 53, 54, 55, 56, 57, 77, 88], dtype=torch.int32)
    sparse_probs_10 = torch.ones((1, 10, 1), dtype=torch.float32)
    pos_10 = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 2, 3], dtype=torch.int64)
    bwin_10 = torch.zeros((1,), dtype=torch.int64)
    emb_10 = torch.arange(10, dtype=torch.float32).view(1, 10, 1)
    out_10 = ops.deepseek_v41_sparse_tree_2b_rejection_verify(
        draft_10,
        sparse_ids_10,
        sparse_probs_10,
        pos_10,
        torch.tensor([False]),
        None,
        None,
        bwin_10,
        emb_10,
    )
    assert bwin_10.item() == 0
    assert out_10[0, 0].item() == 50
    assert out_10[0, 1].item() == -1

    # F11: wide rejection Q=12, pb=p0+2 fails loudly instead of silently degrading to linear.
    draft_12 = torch.zeros((1, 11), dtype=torch.int64)
    sparse_ids_12 = torch.zeros((1, 12, 1), dtype=torch.int32)
    sparse_probs_12 = torch.ones((1, 12, 1), dtype=torch.float32)
    pos_12 = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 3], dtype=torch.int64)
    with pytest.raises(NotImplementedError, match="wide-rejection"):
        ops.deepseek_v41_sparse_tree_2b_rejection_verify(
            draft_12,
            sparse_ids_12,
            sparse_probs_12,
            pos_12,
            torch.tensor([False]),
            None,
            None,
            torch.zeros((1,), dtype=torch.int64),
            torch.zeros((1, 12, 1), dtype=torch.float32),
        )

    # F12: 2-D MRoPE [3, B*Q] succeeds while batched [B, Q] raises ValueError.
    pos_mrope = pos_10.unsqueeze(0).expand(3, -1).contiguous()
    bwin_mrope = torch.zeros((1,), dtype=torch.int64)
    out_mrope = ops.deepseek_v41_sparse_tree_2b_rejection_verify(
        draft_10,
        sparse_ids_10,
        sparse_probs_10,
        pos_mrope,
        torch.tensor([False]),
        None,
        None,
        bwin_mrope,
        torch.zeros((1, 10, 1), dtype=torch.float32),
    )
    torch.testing.assert_close(out_mrope, out_10)

    with pytest.raises(ValueError, match=r"\[axes, 12\]"):
        ops.deepseek_v41_tree_2b_greedy_verify(
            torch.zeros((2, 5), dtype=torch.int64),
            torch.zeros((2, 6), dtype=torch.int64),
            torch.zeros((2, 6), dtype=torch.int64),
            torch.zeros((2, 6), dtype=torch.int64),
            torch.zeros((2,), dtype=torch.int64),
        )


def test_dsv41_forward_does_not_probe_low_memory_empty_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from xllm.python_v2.platforms.musa.models import deepseek_v41 as dsv41

    assert not hasattr(dsv41, "_try_get_attention_step")
    model = object.__new__(dsv41.DeepseekV41ForCausalLM)
    torch.nn.Module.__init__(model)
    model.q6_graphs = SimpleNamespace(enabled=False)
    model._last_graph_local_logits = None
    model._rope_tables = lambda: (torch.zeros(1), torch.zeros(1))
    model.image_token_id = -1
    model.model = lambda *args: torch.zeros((1, 4))
    probed: list[str] = []
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(
            mem_get_info=lambda *_a: probed.append("mem_get_info"),
            empty_cache=lambda: probed.append("empty_cache"),
        ),
        raising=False,
    )
    out = model.forward(torch.zeros((1,), dtype=torch.int64), torch.zeros((1,), dtype=torch.int64))
    assert out.shape == (1, 4)
    assert probed == []


def test_dsv41_assemble_tree_step_rejects_unsupported_k_and_bad_shapes() -> None:
    from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops

    dspark_tree = torch.zeros((2, 8), dtype=torch.int64)
    out_5 = torch.full((2, 5), -99, dtype=torch.int64)
    pos_5 = torch.zeros((2 * 6,), dtype=torch.int64)

    with pytest.raises(ValueError, match="Unsupported num_spec_tokens=6"):
        ops.deepseek_v41_dspark_assemble_tree_step(
            dspark_tree,
            None,
            None,
            torch.full((2, 6), -99, dtype=torch.int64),
            torch.zeros((2 * 7,), dtype=torch.int64),
            6,
            False,
        )

    with pytest.raises(ValueError, match="at least 10 columns"):
        ops.deepseek_v41_dspark_assemble_tree_step(
            dspark_tree,
            None,
            None,
            torch.full((2, 9), -99, dtype=torch.int64),
            torch.zeros((2 * 10,), dtype=torch.int64),
            9,
            False,
        )

    with pytest.raises(ValueError, match="out_draft_tokens must have shape"):
        ops.deepseek_v41_dspark_assemble_tree_step(
            dspark_tree,
            None,
            None,
            torch.full((2, 6), -99, dtype=torch.int64),
            pos_5,
            5,
            False,
        )

    with pytest.raises(ValueError, match="suffix_tokens must have shape"):
        ops.deepseek_v41_dspark_assemble_tree_step(
            dspark_tree,
            torch.zeros((10,), dtype=torch.int64),
            None,
            out_5,
            pos_5,
            5,
            False,
        )

    with pytest.raises(ValueError, match="suffix_tokens must have shape"):
        ops.deepseek_v41_dspark_assemble_tree_step(
            dspark_tree,
            torch.zeros((1, 5), dtype=torch.int64),
            None,
            out_5,
            pos_5,
            5,
            False,
        )

    with pytest.raises(ValueError, match="suffix_mode must have shape"):
        ops.deepseek_v41_dspark_assemble_tree_step(
            dspark_tree,
            None,
            torch.zeros((1,), dtype=torch.int32),
            out_5,
            pos_5,
            5,
            False,
        )


def test_dsv41_delayed_emb_copy_matches_inplace_and_decodes_wide_tree() -> None:
    from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops

    # Wide-tree Q=12 encodings: (win_grp << 8) | w_low.
    emb_wide = torch.arange(12, dtype=torch.float32).view(1, 12, 1).repeat(2, 1, 1)
    bw_wide = torch.tensor([(3 << 8) | 3, (5 << 8) | 14], dtype=torch.int64)
    ops.deepseek_v41_apply_tree_2b_emb_copy(emb_wide, bw_wide, query_width=12)
    assert emb_wide[0, 1].item() == 6.0
    assert emb_wide[0, 2].item() == 7.0
    assert emb_wide[0, 3].item() == 3.0
    assert emb_wide[1, 2].item() == 10.0
    assert emb_wide[1, 3].item() == 11.0
    assert emb_wide[1, 1].item() == 1.0

    # Q=6 inplace greedy verify vs delayed apply_tree_2b_emb_copy across depth-0 (bwin=3) and depth-1 (bwin=14).
    draft = torch.tensor([[10, 11, 12, 20, 21], [10, 11, 12, 20, 21]], dtype=torch.int64)
    target = torch.tensor([[20, 99, 99, 99, 21, 30], [10, 20, 99, 99, 21, 31]], dtype=torch.int64)
    positions = torch.tensor([0, 1, 2, 3, 1, 2, 0, 1, 2, 3, 2, 3], dtype=torch.int64)
    emb_base = torch.arange(12, dtype=torch.float32).view(2, 6, 1)
    emb_inplace = emb_base.clone()
    emb_delayed = emb_base.clone()
    out_inplace = torch.full((2, 6), -1, dtype=torch.int64)
    out_delayed = torch.full((2, 6), -1, dtype=torch.int64)
    bw_inplace = torch.zeros((2,), dtype=torch.int64)
    bw_delayed = torch.zeros((2,), dtype=torch.int64)

    ops.deepseek_v41_tree_2b_greedy_verify(draft, target, positions, out_inplace, bw_inplace, emb_inplace, None)
    ops.deepseek_v41_tree_2b_greedy_verify(draft, target, positions, out_delayed, bw_delayed, None, None)
    ops.deepseek_v41_apply_tree_2b_emb_copy(emb_delayed, bw_delayed, query_width=6)

    assert bw_inplace.tolist() == [3, 14]
    torch.testing.assert_close(bw_delayed, bw_inplace)
    torch.testing.assert_close(out_delayed, out_inplace)
    torch.testing.assert_close(emb_delayed, emb_inplace)


def test_dspark_draft_stage_ring_wrap_reset_and_device_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    from xllm.python_v2.platforms.musa.pipelines.dspark_pipeline import DsparkExecutionPipeline

    events: list[object] = []
    copy_log: list[str] = []
    inject_fail = {"mode": False, "event_create": False}

    class _FakeEvent:
        def __init__(self, device: object = None) -> None:
            if inject_fail["event_create"]:
                raise RuntimeError("injected event creation failure")
            self.device = device
            self.sync_calls = 0
            self.record_calls = 0
            self.recorded_devices: list[object] = []
            events.append(self)

        def record(self, stream: object = None) -> None:
            self.record_calls += 1
            self.recorded_devices.append(stream)

        def synchronize(self) -> None:
            self.sync_calls += 1

    class _FakeMusa:
        @staticmethod
        def Event(device: object = None) -> _FakeEvent:
            return _FakeEvent(device=device)

        @staticmethod
        def current_stream(device: object) -> object:
            return device

        @staticmethod
        def device(_device: object) -> object:
            return nullcontext()

    class _FakeBuf:
        def __init__(self, device: object, kind: str, slot_ref: dict[str, int]) -> None:
            self.device = device
            self.kind = kind
            self.slot_ref = slot_ref

        def numel(self) -> int:
            return 256

        def __getitem__(self, _idx: slice) -> _FakeBuf:
            return self

        def view(self, *_args: object) -> _FakeBuf:
            return self

        def copy_(self, _src: object, non_blocking: bool = False) -> None:
            copy_log.append(f"{self.kind}:{non_blocking}")
            if self.kind == "mode_dev" and inject_fail["mode"]:
                raise RuntimeError("injected mode H2D failure")

    orig_empty = torch.empty

    def _fake_empty(*args: object, **kwargs: object) -> object:
        dev = kwargs.get("device")
        if hasattr(dev, "type") and dev.type == "musa":
            return _FakeBuf(dev, "dev", {})
        if kwargs.get("pin_memory"):
            kwargs = {**kwargs, "pin_memory": False}
        return orig_empty(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch, "musa", _FakeMusa(), raising=False)
    monkeypatch.setattr(torch, "empty", _fake_empty)

    dev0 = SimpleNamespace(type="musa", index=0)
    dev1 = SimpleNamespace(type="musa", index=1)
    stage = DsparkDraftStage(SimpleNamespace(draft_query_width=5))  # type: ignore[arg-type]
    for s in range(8):
        stage._skip_dev_ring[s] = _FakeBuf(dev0, "skip_dev", {})  # type: ignore[assignment]
        stage._merge_dev_tokens_ring[s] = _FakeBuf(dev0, "suf_dev", {})  # type: ignore[assignment]
        stage._merge_dev_mode_ring[s] = _FakeBuf(dev0, "mode_dev", {})  # type: ignore[assignment]

    # 1) Cold event creation failure must abort before emitting non_blocking H2D copy.
    inject_fail["event_create"] = True
    copy_log.clear()
    with pytest.raises(RuntimeError, match="injected event creation failure"):
        stage._stage_full_suffix_tokens([1, 2, 3, 4, 5], 5, 1, 5, dev0)  # type: ignore[arg-type]
    assert all(not entry.endswith(":True") for entry in copy_log)
    inject_fail["event_create"] = False

    # 2) Wrap around 9 steps on _stage_full_suffix_tokens: slot 0 syncs prior event on step 9.
    stage._skip_seq = 0
    for _ in range(9):
        stage._stage_full_suffix_tokens([1, 2, 3, 4, 5], 5, 1, 5, dev0)  # type: ignore[arg-type]
    ev_slot0 = events[0]
    assert ev_slot0.sync_calls == 1
    assert ev_slot0.record_calls == 2

    # 3) Switching dev0 -> dev1 on slot 1 rebuilds dev_buf and creates a NEW dev1 event.
    old_slot1_ev = events[1]
    stage._skip_seq = 1
    stage._stage_full_suffix_tokens([1, 2, 3, 4, 5], 5, 1, 5, dev1)  # type: ignore[arg-type]
    assert old_slot1_ev.sync_calls == 1
    assert old_slot1_ev.record_calls == 1
    new_slot1_ev = stage._skip_events[1]
    assert new_slot1_ev is not old_slot1_ev
    assert new_slot1_ev.device == dev1
    assert new_slot1_ev.recorded_devices == [dev1]

    # 4) Exception on mode_dev.copy_ after suf_dev.copy_ still records event in finally.
    inject_fail["mode"] = True
    with pytest.raises(RuntimeError, match="injected mode H2D failure"):
        stage._stage_partial_suffix([1, 2, -1, -1, -1], [2], 5, 1, 5, dev0)  # type: ignore[arg-type]
    inject_fail["mode"] = False
    merge_ev = stage._merge_events[0]
    assert merge_ev is not None
    assert merge_ev.record_calls == 1

    # 5) DsparkExecutionPipeline.reset_graphs() calls both stage.reset() and runner.reset_graphs().
    runner_reset_calls: list[int] = []
    pipe = object.__new__(DsparkExecutionPipeline)
    pipe._draft_stage = stage
    pipe._runners = [SimpleNamespace(reset_graphs=lambda: runner_reset_calls.append(1))]
    pipe.reset_graphs()
    assert runner_reset_calls == [1]
    assert merge_ev.sync_calls == 1
    assert all(e is None for e in stage._skip_events)
    assert all(e is None for e in stage._merge_events)
    assert all(d is None for d in stage._skip_event_devices)
    assert all(d is None for d in stage._merge_event_devices)


def test_deepseek_v41_musa_graph_calls_use_relaxed_capture_error_mode() -> None:
    """All DSV4.1 MUSA graph capture sites must pass capture_error_mode='relaxed'
    to align with runners/musa_graph.py and avoid ProcessGroupMCCL watchdog aborts.
    """
    import ast
    import inspect

    from xllm.python_v2.platforms.musa import deepseek_v41_verify_replay as verify_replay_mod
    from xllm.python_v2.platforms.musa.models import deepseek_v41_sample_verify as sample_verify_mod
    from xllm.python_v2.platforms.musa.models import deepseek_v41_vision as vision_mod
    from xllm.python_v2.platforms.musa.models.speculative import deepseek_v41_dspark as dspark_mod

    expected_counts = {
        dspark_mod: 2,
        verify_replay_mod: 2,
        sample_verify_mod: 1,
        vision_mod: 1,
    }
    for mod, expected_count in expected_counts.items():
        tree = ast.parse(inspect.getsource(mod))
        matched = 0
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "graph"
                and isinstance(func.value, ast.Attribute)
                and func.value.attr == "musa"
                and isinstance(func.value.value, ast.Name)
                and func.value.value.id == "torch"
            ):
                matched += 1
                mode_kw = next((kw for kw in node.keywords if kw.arg == "capture_error_mode"), None)
                assert mode_kw is not None, f"Missing capture_error_mode in {mod.__name__}:{node.lineno}"
                assert isinstance(mode_kw.value, ast.Constant) and mode_kw.value.value == "relaxed", (
                    f"Expected capture_error_mode='relaxed' in {mod.__name__}:{node.lineno}"
                )
        assert matched == expected_count, (
            f"Expected {expected_count} torch.musa.graph calls in {mod.__name__}, got {matched}"
        )
