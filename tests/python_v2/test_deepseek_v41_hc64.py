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

"""Unit tests for DeepSeek-V4.1 high-concurrency B=33..64 decode & graph bucketing."""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
from xllm.python_v2.model_executor.model_output import ModelOutput as V2ModelOutput
from xllm.python_v2.platforms.musa import deepseek_v41_verify_replay as replay_mod
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
    DeepseekV41AttentionStep,
)
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_tree import Dsv41TreeVerify
from xllm.python_v2.platforms.musa.models import deepseek_v41_attention as attn_mod
from xllm.python_v2.platforms.musa.models import deepseek_v41_engram as engram_mod
from xllm.python_v2.platforms.musa.models import deepseek_v41_sample_verify as sv_mod
from xllm.python_v2.platforms.musa.models.deepseek_v41_attention import DeepseekV41Attention
from xllm.python_v2.platforms.musa.models.deepseek_v41_engram import DeepseekV41Engram
from xllm.python_v2.platforms.musa.models.speculative import deepseek_v41_dspark as dspark_mod


def test_hc64_constants_and_lru_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    assert replay_mod._MAX_BATCH == 64
    assert attn_mod._DECODE_MAX_ROWS == 384
    assert dspark_mod._WCTX_LOCAL_CAP_LIMIT == 384
    assert sv_mod._MAX_SVG_BATCH == 64
    assert 64 in sv_mod._SVG_BATCH_BUCKETS
    assert 48 in sv_mod._SVG_BATCH_BUCKETS

    buckets_64 = ",".join(str(b) for b in (*range(1, 17), 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64))
    monkeypatch.setenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS", buckets_64)
    monkeypatch.delenv("XLLM_DSV41_PRECAPTURE_DP1_CAPS", raising=False)
    monkeypatch.delenv("XLLM_DSV41_DECODE_GRAPH_MAX_ENTRIES", raising=False)
    graphs = replay_mod.Dsv41Q6Graphs(supported_device=True)
    # 28 batch buckets x 10 clean capacities + 17 long buckets = 297 -> floor 384.
    assert graphs.max_entries >= 384

    # Full 1..64 buckets must never evict precaptured graphs.
    monkeypatch.setenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS", ",".join(str(i) for i in range(1, 65)))
    assert replay_mod._default_q6_max_entries() >= 64 * 10 + 17

    assert dspark_mod._wctx_bucket_rows(257, 384) == 320
    assert dspark_mod._wctx_bucket_rows(320, 384) == 320
    assert dspark_mod._wctx_bucket_rows(384, 384) == 384
    assert dspark_mod._wctx_startup_precapture_buckets(384) == (
        12,
        24,
        48,
        64,
        96,
        128,
        160,
        192,
        256,
        320,
        384,
    )


def test_hc64_attention_engram_dspark_gates_to_384(monkeypatch: pytest.MonkeyPatch) -> None:
    attn = DeepseekV41Attention.__new__(DeepseekV41Attention)
    attn._skip_verify_qdq = True
    attn._q_proj_fp8_t = None
    attn.n_heads = 64
    attn.n_groups = 8
    attn._verify_output_weight = torch.zeros(1, 1)
    attn._verify_library = "fake.so"
    step = SimpleNamespace(is_spec_verify=True)
    for rows in (192, 256, 258, 320, 384):
        assert attn._use_tp8_projection(step, rows) is True
    assert attn._use_tp8_projection(step, 385) is False

    monkeypatch.setattr(attn_mod.ops, "deepseek_v41_block32_qdq", lambda x: (x.clone(), None))
    monkeypatch.setattr(attn, "_project_query", lambda x, verify: x)
    q384 = torch.zeros(384, 8, dtype=torch.bfloat16)
    _, idx384 = attn._prepare_queries(q384, verify=False)
    assert idx384 is q384
    q385 = torch.zeros(385, 8, dtype=torch.bfloat16)
    _, idx385 = attn._prepare_queries(q385, verify=False)
    assert idx385 is not q385

    # Engram sharded projection custom AR up to 384 rows.
    calls: list[str] = []
    reduced_out = torch.zeros((384, 20), dtype=torch.bfloat16)
    fake_runtime = SimpleNamespace(
        dsv41_allreduce_tp=lambda kv: (calls.append("custom") or reduced_out)
    )
    monkeypatch.setitem(__import__("sys").modules, "xllm_runtime", fake_runtime)
    monkeypatch.setattr(
        engram_mod.communication,
        "tp_all_reduce",
        lambda kv: calls.append("mccl"),
    )
    monkeypatch.setattr(
        engram_mod.ops,
        "deepseek_v41_engram_gate",
        lambda _h, kv, *_a: kv,
        raising=False,
    )

    class _FakeMusaTensor:
        def __init__(self, inner: torch.Tensor) -> None:
            self._inner = inner
            self.device = SimpleNamespace(type="musa")
            self.dtype = inner.dtype

        def size(self, dim: int) -> int:
            return self._inner.size(dim)

    inj = engram_mod._EngramInjection.__new__(engram_mod._EngramInjection)
    torch.nn.Module.__init__(inj)
    inj.local_weight = torch.zeros((20, 8), dtype=torch.bfloat16)
    inj.local_scale = torch.ones((1,), dtype=torch.float32)
    inj.query_weight = torch.zeros((1,), dtype=torch.bfloat16)
    inj.key_weight = torch.zeros((1,), dtype=torch.bfloat16)
    inj._proj_fp8_t = None
    inj._proj_col_scale = None

    raw384 = _FakeMusaTensor(torch.ones((384, 20), dtype=torch.bfloat16))
    monkeypatch.setattr(engram_mod.ops, "deepseek_v41_engram_projection", lambda *_: raw384, raising=False)
    calls.clear()
    out384 = inj(
        torch.zeros((384, 4, 4), dtype=torch.bfloat16),
        torch.zeros((384, 8), dtype=torch.bfloat16),
        torch.ones((384,), dtype=torch.bool),
    )
    assert calls == ["custom"]
    assert out384 is reduced_out

    raw385 = _FakeMusaTensor(torch.ones((385, 20), dtype=torch.bfloat16))
    monkeypatch.setattr(engram_mod.ops, "deepseek_v41_engram_projection", lambda *_: raw385, raising=False)
    calls.clear()
    out385 = inj(
        torch.zeros((385, 4, 4), dtype=torch.bfloat16),
        torch.zeros((385, 8), dtype=torch.bfloat16),
        torch.ones((385,), dtype=torch.bool),
    )
    assert calls == ["mccl"]
    assert out385 is raw385


def test_q6_padded_bucket_selection_and_padding_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    entries: dict[tuple[int, int], object] = {
        (16, 12288): object(),
        (20, 12288): object(),
        (32, 12288): object(),
        (40, 12288): object(),
        (48, 21504): object(),
        (64, 12288): object(),
        (64, 21504): object(),
    }
    # Prefers smallest larger batch with exact target capacity (12288).
    assert replay_mod._select_padded_captured_bucket(entries, 37, 9000, 71, 128) == (40, 12288)
    # Falls back to smallest larger (batch, cap) covering 16K context.
    assert replay_mod._select_padded_captured_bucket(entries, 37, 17000, 133, 128) == (48, 21504)
    # Exact target_cap=21504 hit at 48.
    assert replay_mod._select_padded_captured_bucket(entries, 45, 17000, 133, 128) == (48, 21504)
    # Above max captured batch returns None.
    assert replay_mod._select_padded_captured_bucket(entries, 64, 9000, 71, 128) is None

    monkeypatch.setenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS", "1,2,16,20,24,32,40,48,56,64")
    assert replay_mod._snap_capture_batch(15) == 15
    assert replay_mod._snap_capture_batch(16) == 16
    assert replay_mod._snap_capture_batch(17) == 20
    assert replay_mod._snap_capture_batch(37) == 40
    assert replay_mod._snap_capture_batch(61) == 64

    # Verify padded inputs point dummy requests exclusively to reserved block 0.
    real_batch, bucket_batch = 18, 20
    tokens = torch.arange(1, real_batch * 6 + 1, dtype=torch.int64)
    positions = torch.arange(100, 100 + real_batch * 6, dtype=torch.int64)
    swa_table = torch.full((real_batch, 4), 7, dtype=torch.int32)
    comp1 = torch.full((real_batch, 8), 9, dtype=torch.int32)
    comp2 = torch.full((real_batch, 4), 11, dtype=torch.int32)
    lb_ids = torch.full((real_batch, 3), 5, dtype=torch.int64)
    lb_pos = torch.full((real_batch,), 97, dtype=torch.int64)
    tree = Dsv41TreeVerify(
        tuple(f"r{i}" for i in range(real_batch)),
        positions,
        tuple(100 + i * 6 for i in range(real_batch)),
        (6,) * real_batch,
    )
    state = DeepseekV41AttentionStep(
        caches=(),
        swa_table=swa_table,
        compressed_tables={1: comp1, 2: comp2},
        query_lengths=(6,) * real_batch,
        context_lengths=(106,) * real_batch,
        tree=tree,
        engram_lookback_token_ids=lb_ids,
        engram_lookback_positions=lb_pos,
    )
    p_tok, p_pos, p_state = replay_mod._pad_q6_replay_inputs(tokens, positions, state, real_batch, bucket_batch)
    assert p_tok.shape == (bucket_batch * 6,)
    assert torch.equal(p_tok[: real_batch * 6], tokens)
    assert torch.equal(p_tok[real_batch * 6 :], torch.zeros(12, dtype=torch.int64))
    assert torch.equal(p_pos[: real_batch * 6], positions)
    assert p_pos[real_batch * 6 :].tolist() == [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]
    assert torch.equal(p_state.swa_table[:real_batch], swa_table)
    assert torch.equal(p_state.swa_table[real_batch:], torch.zeros((2, 4), dtype=torch.int32))
    assert torch.equal(p_state.compressed_tables[1][real_batch:], torch.zeros((2, 8), dtype=torch.int32))
    assert torch.equal(p_state.compressed_tables[2][real_batch:], torch.zeros((2, 4), dtype=torch.int32))
    assert p_state.engram_lookback_token_ids is not None
    assert torch.equal(p_state.engram_lookback_token_ids[real_batch:], torch.zeros((2, 3), dtype=torch.int64))
    assert p_state.query_lengths == (6,) * bucket_batch
    assert len(p_state.context_lengths) == bucket_batch
    assert p_state.tree is not None and p_state.tree.num_requests == bucket_batch


def test_try_live_graph_replays_padded_bucket_without_lazy_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    real_batch, bucket_batch, cap = 37, 40, 12288
    real_rows, bucket_rows = real_batch * 6, bucket_batch * 6
    caches = (SimpleNamespace(swa=torch.zeros((16, 128, 8), dtype=torch.bfloat16)),)

    replayed: list[int] = []
    capture_called: list[int] = []

    def _fail_capture(*_args: object, **_kwargs: object) -> object:
        capture_called.append(1)
        raise AssertionError("try_live_graph must reuse captured padded bucket without lazy capture")

    monkeypatch.setattr(replay_mod, "_capture_bucket", _fail_capture)
    monkeypatch.setattr(replay_mod, "_Q6_PAD_TO_CAPTURED_BUCKET", True)

    hidden_buf = torch.arange(bucket_rows * 4, dtype=torch.bfloat16).view(bucket_rows, 4)
    greedy_buf = torch.arange(bucket_rows, dtype=torch.int64)
    logits_buf = torch.arange(bucket_rows * 8, dtype=torch.bfloat16).view(bucket_rows, 8)
    out_obj = V2ModelOutput(
        hidden_states=hidden_buf,
        aux_hidden_states=None,
        precomputed_greedy_tokens=greedy_buf,
        precomputed_local_logits=logits_buf,
    )

    captured_step = DeepseekV41AttentionStep(
        caches=caches,
        swa_table=torch.full((bucket_batch, 96), -1, dtype=torch.int32),
        compressed_tables={1: torch.full((bucket_batch, 96), -1, dtype=torch.int32)},
        query_lengths=(6,) * bucket_batch,
        context_lengths=(128,) * bucket_batch,
        tree=None,
    )

    class _FakeEngram:
        ready_flags = None
        expected_seq = None

        def replay_prepare(self, _model, toks, dst_toks, pos, dst_pos, dst_step, src_step, prev_cols, **_kw):
            assert toks.numel() == bucket_rows
            assert src_step.swa_table.size(0) == bucket_batch
            assert torch.equal(src_step.swa_table[real_batch:], torch.zeros((3, 72), dtype=torch.int32))
            dst_toks.copy_(toks)
            dst_pos.copy_(pos)
            return None, {0: src_step.swa_table.size(1), 1: src_step.compressed_tables[1].size(1)}, True

    entry = replay_mod.LiveVerifyGraph(
        tokens=torch.zeros(bucket_rows, dtype=torch.int64),
        positions=torch.zeros(bucket_rows, dtype=torch.int64),
        captured_step=captured_step,
        engram=_FakeEngram(),
        graph=SimpleNamespace(replay=lambda: replayed.append(bucket_batch)),
        stream=None,
        output=out_obj,
        staged_swa=(),
        staged_compressed=(),
        local_logits=logits_buf,
        swa_branch_a_fused=True,
        compressed_branch_a_fused=True,
    )

    graphs = replay_mod.Dsv41Q6Graphs(supported_device=True)
    graphs.entries[(bucket_batch, cap)] = entry

    inner_model = SimpleNamespace(engram=object(), _pending_unified_commit=None, _pending_tree=None, _pending_verify=None)
    model = SimpleNamespace(
        q6_graphs=graphs,
        model=inner_model,
        cfg=SimpleNamespace(tp_size=8, ep_size=8, tp_rank=1),
        _last_graph_local_logits=None,
    )

    tokens = torch.arange(real_rows, dtype=torch.int64)
    positions = torch.tensor(
        [8000 + j for _ in range(real_batch) for j in range(6)],
        dtype=torch.int64,
    )
    tree = Dsv41TreeVerify(
        tuple(f"req_{i}" for i in range(real_batch)),
        positions,
        tuple(8000 for _ in range(real_batch)),
        (6,) * real_batch,
    )
    state = DeepseekV41AttentionStep(
        caches=caches,
        swa_table=torch.full((real_batch, 72), 3, dtype=torch.int32),
        compressed_tables={1: torch.full((real_batch, 72), 5, dtype=torch.int32)},
        query_lengths=(6,) * real_batch,
        context_lengths=(8500,) * real_batch,
        tree=tree,
    )

    with set_forward_context(ForwardContext({})):
        result = replay_mod.try_live_graph(model, tokens, positions, None, state)
    assert not capture_called
    assert replayed == [bucket_batch]
    assert isinstance(result, V2ModelOutput)
    assert result.hidden_states.shape == (real_rows, 4)
    assert result.precomputed_greedy_tokens is not None
    assert result.precomputed_greedy_tokens.shape == (real_rows,)
    assert result.precomputed_local_logits is not None
    assert result.precomputed_local_logits.shape == (real_rows, 8)
    assert model._last_graph_local_logits is not None
    assert model._last_graph_local_logits[0] == result.hidden_states.data_ptr()
    assert model._last_graph_local_logits[1].shape == (real_rows, 8)
    # Pending commit MUST retain the original un-padded state (real_batch requests only).
    assert inner_model._pending_unified_commit is not None
    assert inner_model._pending_unified_commit.state is state
    assert inner_model._pending_unified_commit.state.tree.num_requests == real_batch


def test_dspark_forward_tree_2b_reuses_padded_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    real_batch, bucket_batch = 37, 40
    qw = 5
    table_cols = dspark_mod._DRAFT_GRAPH_TABLE_COLS
    caches = (torch.zeros((8, 128, 8), dtype=torch.bfloat16),)
    replayed: list[int] = []

    model = dspark_mod.DeepseekV41DsparkForCausalLM.__new__(dspark_mod.DeepseekV41DsparkForCausalLM)
    torch.nn.Module.__init__(model)
    model.cfg = SimpleNamespace(tp_rank=0)
    model.device = torch.device("cpu")
    model._tree_graphs = OrderedDict()
    model._ring_cols_cache = {}

    tok_buf = torch.full((bucket_batch * qw,), -1, dtype=torch.int64)
    pos_buf = torch.full((bucket_batch * qw,), -1, dtype=torch.int64)
    tbl_buf = torch.full((bucket_batch, table_cols), -1, dtype=torch.int64)
    ctx_buf = torch.full((bucket_batch,), -1, dtype=torch.int64)
    tree_out = torch.arange(bucket_batch * 8, dtype=torch.int64).view(bucket_batch, 8)

    model._tree_graphs[(bucket_batch, table_cols, True)] = dspark_mod._DraftTreeGraphEntry(
        tokens=tok_buf,
        positions=pos_buf,
        table=tbl_buf,
        previous_contexts=ctx_buf,
        caches=caches,
        graph=SimpleNamespace(replay=lambda: replayed.append(bucket_batch)),
        stream=None,
        tree_out=tree_out,
    )

    input_ids = torch.arange(1, real_batch * qw + 1, dtype=torch.int64)
    positions = torch.arange(200, 200 + real_batch * qw, dtype=torch.int64)
    block_table = torch.full((real_batch, 8), 4, dtype=torch.int64)
    prev_ctx = torch.full((real_batch,), 200, dtype=torch.int64)
    meta = dspark_mod.DsparkSwaMetadata(caches, block_table, prev_ctx, qw, tree_verify=True, fused_linear_draft=False)

    padded_key = (bucket_batch, table_cols, True)
    out = model._replay_padded_tree_graph(padded_key, model._tree_graphs[padded_key], input_ids, positions, meta)
    assert replayed == [bucket_batch]
    assert out.shape == (real_batch, 8)
    assert torch.equal(out, tree_out[:real_batch])
    assert torch.equal(tok_buf[: real_batch * qw], input_ids)
    assert torch.equal(tok_buf[real_batch * qw :], torch.zeros((bucket_batch - real_batch) * qw, dtype=torch.int64))
    assert pos_buf[real_batch * qw :].tolist() == [0, 1, 2, 3, 4] * (bucket_batch - real_batch)
    assert torch.equal(tbl_buf[real_batch:], torch.zeros((bucket_batch - real_batch, table_cols), dtype=torch.int64))
    assert torch.equal(ctx_buf[real_batch:], torch.zeros((bucket_batch - real_batch,), dtype=torch.int64))


def test_dspark_decoder_layer_fallback_moe_passes_is_spec_verify() -> None:
    """Fallback MoE path in DSpark draft layer must pass is_spec_verify=True so
    rows=165..320 (B=33..64) never enter graph-unsafe FP4 prefill_auto."""
    import inspect

    src = inspect.getsource(dspark_mod._DraftLayer.forward)
    assert "self.moe(ffn_in, input_ids, is_spec_verify=True)" in src


def test_dspark_snap_capture_batch_and_warmup_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    monkeypatch.delenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS", raising=False)
    assert dspark_mod._snap_draft_capture_batch(16) == 16
    assert dspark_mod._snap_draft_capture_batch(17) == 20
    assert dspark_mod._snap_draft_capture_batch(31) == 32
    assert dspark_mod._snap_draft_capture_batch(61) == 64

    monkeypatch.setenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS", "1,8,16,24,32,48,64")
    assert dspark_mod._snap_draft_capture_batch(17) == 24
    assert dspark_mod._snap_draft_capture_batch(33) == 48

    # Startup warmup descends 64->20 and must capture every scheduled bucket
    # rather than padding B=20..60 into B=64.
    src = inspect.getsource(dspark_mod.DeepseekV41DsparkForCausalLM.forward_tree_2b)
    assert "and not metadata.is_graph_warmup" in src
