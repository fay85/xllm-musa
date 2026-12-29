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

import os
import tempfile
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.model_executor.model_input import (
    ModelInput,
    PcpHiddenLayout,
    PcpStepInfo,
    ShardedEmbedding,
)
from xllm.python_v2.model_executor.model_output import ModelOutput as V2ModelOutput
from xllm.python_v2.model_executor.runner import RunnerConfig
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.execution_metadatas.pcp_metadata import (
    PcpMetadata,
    build_pcp_metadata,
    validate_sharded_embedding_for_metadata,
)
from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5Model
from xllm.python_v2.platforms.musa.models.qwen4 import Qwen4ForCausalLM, Qwen4Model
from xllm.python_v2.platforms.musa.models.speculative.qwen3_5_mtp import Qwen3_5MtpModel
from xllm.python_v2.platforms.musa.ops.distributed import communication as musa_distributed
from xllm.python_v2.platforms.musa.ops.distributed import pcp_exchange as pcp_ex_mod
from xllm.python_v2.platforms.musa.ops.distributed.pcp_exchange import (
    PcpExchange,
    _DeferredKv,
    _DeferredState,
    drain_pending_deferred_sync,
)
from xllm.python_v2.platforms.musa.runners.eager import EagerRunner


def _make_paged_metadata(
    query_lengths: tuple[int, ...], kv_lengths: tuple[int, ...], *, include_block_table: bool = True
) -> PagedAttentionMetadata:
    total_q = sum(query_lengths)
    cu = [0]
    for q in query_lengths:
        cu.append(cu[-1] + q)
    return PagedAttentionMetadata(
        caches=(),
        slot_mapping=torch.arange(total_q, dtype=torch.int32),
        block_table=torch.zeros((len(query_lengths), 1), dtype=torch.int32) if include_block_table else None,
        kv_seq_lens=torch.tensor(kv_lengths, dtype=torch.int32),
        cu_seqlens=torch.tensor(cu, dtype=torch.int32),
        query_lengths=query_lengths,
        kv_lengths=kv_lengths,
        max_query_len=max(query_lengths),
        max_seq_len=max(kv_lengths),
        is_prefill=True,
        is_graph=False,
    )


def _make_input_batch(input_ids: torch.Tensor, positions: torch.Tensor) -> InputBatch:
    n = int(input_ids.numel())
    return InputBatch(
        input_ids=input_ids,
        positions=positions,
        num_reqs=1,
        num_tokens=n,
        num_scheduled_tokens=(n,),
        num_computed_tokens=(0,),
        query_start_loc=(0, n),
        is_prefilling=(True,),
        num_tokens_after_padding=n,
    )


class _StaticPagedBuilder:
    metadata_type = PagedAttentionMetadata

    def __init__(self, metadata: PagedAttentionMetadata) -> None:
        self._metadata = metadata

    def build(self, _batch: object, _raw: object) -> PagedAttentionMetadata:
        return self._metadata

    def validate(self, _value: object) -> None:
        return None


def test_qwen4_cp1_select_hidden_rows_without_pcp_cache() -> None:
    model = Qwen4ForCausalLM.__new__(Qwen4ForCausalLM)
    nn.Module.__init__(model)
    inner = Qwen4Model.__new__(Qwen4Model)
    nn.Module.__init__(inner)
    assert "_last_pcp_selected_hidden" not in inner.__dict__
    model.model = inner
    model.lm_head = nn.Linear(32, 16, bias=False)

    hidden = torch.randn(3, 32, dtype=torch.float32)
    selected_idxes = torch.tensor([2], dtype=torch.int64)

    out = model.select_hidden_rows(hidden, selected_idxes)
    assert out.shape == (1, 32)
    torch.testing.assert_close(out, hidden[2:3])

    logits = model.compute_logits(hidden, selected_idxes)
    assert logits.shape == (1, 16)
    torch.testing.assert_close(logits, model.lm_head(hidden[2:3]))


def test_qwen3_5_model_without_cache_attr_defaults_to_none() -> None:
    bare = Qwen3_5Model.__new__(Qwen3_5Model)
    nn.Module.__init__(bare)
    assert bare.pop_last_pcp_selected_hidden() is None

    holder = Qwen3_5ForCausalLM.__new__(Qwen3_5ForCausalLM)
    nn.Module.__init__(holder)
    holder.model = nn.Identity()
    hidden = torch.randn(3, 32)
    out = holder.select_hidden_rows(hidden, torch.tensor([1]))
    torch.testing.assert_close(out, hidden[1:2])


@pytest.mark.parametrize("enable_prefix_cache", [False, True])
def test_build_pcp_metadata_short_non_final_first_chunk_keeps_sync(enable_prefix_cache: bool) -> None:
    meta = _make_paged_metadata((512,), (512,))
    with mock.patch.object(musa_distributed, "has_cp_group", return_value=True):
        pcp_default = build_pcp_metadata(
            num_rows=512,
            cp_size=2,
            cp_rank=0,
            instance_role="PREFILL",
            enable_prefix_cache=enable_prefix_cache,
            paged_metadata=meta,
            gdn_metadata=None,
        )
        assert pcp_default is not None
        assert pcp_default.replicate_final_state is True
        assert pcp_default.replicate_live_gdn_state is True

        pcp_non_final = build_pcp_metadata(
            num_rows=512,
            cp_size=2,
            cp_rank=0,
            instance_role="PREFILL",
            enable_prefix_cache=enable_prefix_cache,
            paged_metadata=meta,
            gdn_metadata=None,
            step_info=PcpStepInfo(is_final_prefill_chunk=False),
        )
        assert pcp_non_final is not None
        assert pcp_non_final.replicate_final_state is True
        assert pcp_non_final.replicate_live_gdn_state is True

        pcp_final = build_pcp_metadata(
            num_rows=512,
            cp_size=2,
            cp_rank=0,
            instance_role="PREFILL",
            enable_prefix_cache=enable_prefix_cache,
            paged_metadata=meta,
            gdn_metadata=None,
            step_info=PcpStepInfo(is_final_prefill_chunk=True),
        )
        assert pcp_final is not None
        assert pcp_final.replicate_final_state is enable_prefix_cache
        assert pcp_final.replicate_live_gdn_state is False


@pytest.mark.parametrize("enable_prefix_cache", [False, True])
def test_build_pcp_metadata_multibatch_mixed_final_keeps_sync(enable_prefix_cache: bool) -> None:
    meta = _make_paged_metadata((256, 1024), (256, 1024))
    with mock.patch.object(musa_distributed, "has_cp_group", return_value=True):
        pcp = build_pcp_metadata(
            num_rows=1280,
            cp_size=2,
            cp_rank=0,
            instance_role="PREFILL",
            enable_prefix_cache=enable_prefix_cache,
            paged_metadata=meta,
            gdn_metadata=None,
            step_info=PcpStepInfo(is_final_prefill_chunk=False),
        )
        assert pcp is not None
        assert pcp.replicate_final_state is True
        assert pcp.replicate_live_gdn_state is True

        pcp_final = build_pcp_metadata(
            num_rows=1280,
            cp_size=2,
            cp_rank=0,
            instance_role="PREFILL",
            enable_prefix_cache=enable_prefix_cache,
            paged_metadata=meta,
            gdn_metadata=None,
            step_info=PcpStepInfo(is_final_prefill_chunk=True),
        )
        assert pcp_final is not None
        assert pcp_final.replicate_final_state is enable_prefix_cache
        assert pcp_final.replicate_live_gdn_state is False


def test_coalesced_kv_pack_failure_raises_instead_of_fallback() -> None:
    meta = _make_paged_metadata((512,), (512,))
    with mock.patch.object(musa_distributed, "has_cp_group", return_value=True):
        pcp_meta = build_pcp_metadata(
            num_rows=512,
            cp_size=2,
            cp_rank=1,
            instance_role="PREFILL",
            enable_prefix_cache=True,
            paged_metadata=meta,
            gdn_metadata=None,
        )
    assert pcp_meta is not None
    exchange = PcpExchange(pcp_meta)

    class _FakeMusaTensor:
        def __init__(self, nbytes: int, aligned: bool = True) -> None:
            self._nbytes = nbytes
            self._aligned = aligned
            self.device = SimpleNamespace(type="musa")

        def numel(self) -> int:
            return self._nbytes

        def element_size(self) -> int:
            return 1

        def is_contiguous(self) -> bool:
            return True

        def data_ptr(self) -> int:
            return 16 if self._aligned else 18

    dummy_cache = torch.empty((1,))
    rows_aligned = _FakeMusaTensor(32, aligned=True)
    rows_unaligned = _FakeMusaTensor(32, aligned=False)
    exchange._deferred_kv = [
        _DeferredKv(rows_aligned, dummy_cache, dummy_cache, 1, 8, False),  # type: ignore[arg-type]
        _DeferredKv(rows_unaligned, dummy_cache, dummy_cache, 1, 8, False),  # type: ignore[arg-type]
    ]
    with (
        mock.patch.object(torch, "empty", return_value=torch.empty((2, 32), dtype=torch.uint8)),
        pytest.raises(RuntimeError, match="16-byte aligned"),
    ):
        exchange._launch_coalesced_kv(root_rank=1)

    exchange._deferred_kv = [
        _DeferredKv(rows_aligned, dummy_cache, dummy_cache, 1, 8, False),  # type: ignore[arg-type]
        _DeferredKv(rows_aligned, dummy_cache, dummy_cache, 1, 8, False),  # type: ignore[arg-type]
    ]
    fake_ops = SimpleNamespace(multi_tensor_pack_bytes=lambda _srcs, _dst: False)
    with (
        mock.patch.object(torch, "empty", return_value=torch.empty((2, 32), dtype=torch.uint8)),
        mock.patch.object(torch.ops, "xllm_ops", fake_ops, create=True),
        pytest.raises(RuntimeError, match="multi_tensor_pack_bytes failed for coalesced KV"),
    ):
        exchange._launch_coalesced_kv(root_rank=1)

    class _FakeMusaCache:
        def __init__(self, aligned: bool) -> None:
            self.device = SimpleNamespace(type="musa")
            self.shape = (4, 32)
            self._aligned = aligned

        def is_contiguous(self) -> bool:
            return True

        def __getitem__(self, _slice: slice) -> _FakeMusaTensor:
            return _FakeMusaTensor(32, aligned=self._aligned)

    idx_t = torch.tensor([1], dtype=torch.int64)
    exchange._deferred_states = [
        _DeferredState(cache=_FakeMusaCache(aligned=True), indices=idx_t, single_slot_id=1),  # type: ignore[arg-type]
        _DeferredState(cache=_FakeMusaCache(aligned=False), indices=idx_t, single_slot_id=1),  # type: ignore[arg-type]
    ]
    groups, uncoalesced = exchange._partition_coalesced_states()
    assert len(uncoalesced) == 0
    assert len(groups) == 1 and groups[0][0] == 32 and len(groups[0][1]) == 2


def test_drain_pending_deferred_sync_waits_all_and_keeps_alive_until_done() -> None:
    events: list[str] = []

    class _KeepAlive(list):
        def __init__(self, label: str) -> None:
            super().__init__([label])
            self._label = label

        def clear(self) -> None:
            events.append(f"clear:{self._label}")
            super().clear()

    class _Work:
        def __init__(self, label: str, fail: bool = False) -> None:
            self._label = label
            self._fail = fail

        def wait(self) -> None:
            events.append(f"wait:{self._label}")
            if self._fail:
                raise RuntimeError("boom")

    pending = pcp_ex_mod._get_pending_deferred_works()
    pending.clear()
    pending.append((_Work("first", fail=True), _KeepAlive("first"), lambda: events.append("post:first")))
    pending.append((_Work("second", fail=False), _KeepAlive("second"), lambda: events.append("post:second")))

    with pytest.raises(RuntimeError, match="boom"):
        drain_pending_deferred_sync()

    assert events == ["wait:first", "wait:second", "clear:first", "clear:second"]
    assert pending == []


def test_sharded_embedding_layout_validation_rejects_mismatch() -> None:
    meta = _make_paged_metadata((257,), (257,))
    with mock.patch.object(musa_distributed, "has_cp_group", return_value=True):
        pcp_meta = build_pcp_metadata(
            num_rows=257,
            cp_size=2,
            cp_rank=1,
            instance_role="PREFILL",
            enable_prefix_cache=True,
            paged_metadata=meta,
            gdn_metadata=None,
        )
    assert pcp_meta is not None
    good = ShardedEmbedding(tensor=torch.zeros((1, 8)), global_rows=257, row_offsets=(0, 256, 257))
    validate_sharded_embedding_for_metadata(good, pcp_meta)

    with pytest.raises(RuntimeError, match="without an active PcpMetadata"):
        validate_sharded_embedding_for_metadata(good, None)

    wrong_offsets = ShardedEmbedding(tensor=torch.zeros((1, 8)), global_rows=257, row_offsets=(0, 128, 257))
    with pytest.raises(ValueError, match="does not match target plan"):
        validate_sharded_embedding_for_metadata(wrong_offsets, pcp_meta)

    wrong_local = ShardedEmbedding(tensor=torch.zeros((2, 8)), global_rows=257, row_offsets=(0, 256, 257))
    with pytest.raises(ValueError, match="local rows"):
        validate_sharded_embedding_for_metadata(wrong_local, pcp_meta)


def test_select_hidden_rows_validates_indices_and_blocks_sharded_fallback() -> None:
    holder = Qwen3_5ForCausalLM.__new__(Qwen3_5ForCausalLM)
    nn.Module.__init__(holder)
    inner = Qwen3_5Model.__new__(Qwen3_5Model)
    nn.Module.__init__(inner)
    holder.model = inner
    sharded_hidden = torch.randn(4, 16)
    cached = torch.randn(1, 16)

    inner._last_pcp_selected_hidden = cached
    inner._last_pcp_selected_idxes = (7,)
    inner._last_pcp_output_sharded = True
    out = holder.select_hidden_rows(sharded_hidden, torch.tensor([7], dtype=torch.int64))
    assert out is cached

    inner._last_pcp_selected_hidden = cached
    inner._last_pcp_selected_idxes = (7,)
    inner._last_pcp_output_sharded = True
    with pytest.raises(ValueError, match="does not match"):
        holder.select_hidden_rows(sharded_hidden, torch.tensor([6], dtype=torch.int64))

    inner._last_pcp_selected_hidden = None
    inner._last_pcp_selected_idxes = None
    inner._last_pcp_output_sharded = True
    with pytest.raises(RuntimeError, match="sharded PCP hidden"):
        holder.select_hidden_rows(sharded_hidden, torch.tensor([7], dtype=torch.int64))


def _make_stub_target_and_draft(cp_rank: int, hidden_size: int = 8) -> tuple[Qwen3_5ForCausalLM, Qwen3_5MtpModel]:
    cfg = SimpleNamespace(
        tp_size=1,
        cp_size=2,
        cp_rank=cp_rank,
        instance_role="PREFILL",
        enable_prefix_cache=True,
        rope_scaling_mrope_section=(),
    )

    def _target_run_layers(
        h: torch.Tensor,
        p: torch.Tensor,
        *,
        initial_residual: torch.Tensor | None = None,
        first_layer_prenormed: bool = False,
    ) -> tuple[torch.Tensor, None]:
        assert initial_residual is None
        assert first_layer_prenormed is False
        return h + p.unsqueeze(-1).float() * 0.01, None

    def _draft_run_layers(
        h: torch.Tensor,
        _p: torch.Tensor,
        *,
        initial_residual: torch.Tensor | None = None,
        first_layer_prenormed: bool = False,
    ) -> tuple[torch.Tensor, None]:
        assert initial_residual is None
        assert first_layer_prenormed is False
        return h, None

    target = Qwen3_5ForCausalLM.__new__(Qwen3_5ForCausalLM)
    nn.Module.__init__(target)
    t_inner = Qwen3_5Model.__new__(Qwen3_5Model)
    nn.Module.__init__(t_inner)
    t_inner.cfg = cfg
    t_inner.embed_tokens = lambda ids: torch.stack([ids.float() + 1.0] * hidden_size, dim=-1)  # type: ignore[method-assign]
    t_inner._run_layers = _target_run_layers  # type: ignore[method-assign]
    target.model = t_inner

    draft = Qwen3_5MtpModel.__new__(Qwen3_5MtpModel)
    nn.Module.__init__(draft)
    draft.cfg = cfg
    draft.embed_tokens = lambda ids: torch.stack([ids.float() + 2.0] * hidden_size, dim=-1)  # type: ignore[method-assign]
    draft.pre_fc_norm_embedding = nn.Identity()
    draft.pre_fc_norm_hidden = nn.Identity()
    fc = nn.Linear(2 * hidden_size, hidden_size, bias=False)
    with torch.no_grad():
        eye = torch.eye(hidden_size, dtype=fc.weight.dtype)
        fc.weight.copy_(torch.cat((eye, eye), dim=1))
    draft.fc = fc
    draft._run_layers = _draft_run_layers  # type: ignore[method-assign]
    return target, draft


def _gloo_pcp_worker(rank: int, init_file: str, result_queue: mp.Queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
    )
    cp_group = dist.new_group(ranks=[0, 1])
    results: dict[str, object] = {}
    try:
        with (
            mock.patch.object(musa_distributed, "has_cp_group", return_value=True),
            mock.patch.object(musa_distributed, "cp_group", return_value=cp_group),
        ):
            # Case 1 & 2: single-seq short non-final first chunk (512 rows), prefix_cache False and True.
            for enable_pc in (False, True):
                num_rows = 512
                meta = _make_paged_metadata((num_rows,), (num_rows,))
                pcp_meta = build_pcp_metadata(
                    num_rows=num_rows,
                    cp_size=2,
                    cp_rank=rank,
                    instance_role="PREFILL",
                    enable_prefix_cache=enable_pc,
                    paged_metadata=meta,
                    gdn_metadata=None,
                    step_info=PcpStepInfo(is_final_prefill_chunk=False),
                )
                assert pcp_meta is not None
                exchange = PcpExchange(pcp_meta)
                num_kv_heads, head_dim = 1, 4
                k_cache = torch.zeros((num_rows, 1, num_kv_heads, head_dim), dtype=torch.float32)
                v_cache = torch.zeros((num_rows, 1, num_kv_heads, head_dim), dtype=torch.float32)
                local_begin = pcp_meta.row_offsets[rank]
                local_end = pcp_meta.row_offsets[rank + 1]
                local_k = torch.arange(local_begin, local_end, dtype=torch.float32).view(-1, 1, 1).expand(-1, 1, 4) + 1
                local_v = local_k.clone()
                if exchange.receives_prefix_state:
                    exchange.expect_prefix_kv(num_kv_heads, head_dim, torch.float32, torch.float32, torch.device("cpu"))
                exchange.exchange_kv(local_k, local_v, num_kv_heads, head_dim, k_cache, v_cache)
                gdn_cache = torch.zeros((2, 1), dtype=torch.int64)
                gdn_cache[1, 0] = num_rows if rank == 1 else local_end
                exchange.defer_final_state(gdn_cache, torch.tensor([1], dtype=torch.int64), single_slot_id=1)
                exchange.complete_deferred_transfers(defer_sync=False)
                exchange.join_pending_sends()
                if rank == 0:
                    kv_rows_written = int((k_cache[:, 0, 0, 0] > 0).sum().item())
                    results[f"single_pc_{enable_pc}"] = (kv_rows_written, int(gdn_cache[1, 0].item()))

            # Case 3: multibatch A=256 (final) + B=1024 (non-final) -> batch is NOT final.
            meta_mb = _make_paged_metadata((256, 1024), (256, 1024))
            pcp_mb = build_pcp_metadata(
                num_rows=1280,
                cp_size=2,
                cp_rank=rank,
                instance_role="PREFILL",
                enable_prefix_cache=True,
                paged_metadata=meta_mb,
                gdn_metadata=None,
                step_info=PcpStepInfo(is_final_prefill_chunk=False),
            )
            assert pcp_mb is not None
            ex_mb = PcpExchange(pcp_mb)
            gdn_mb = torch.zeros((3, 1), dtype=torch.int64)
            if rank == 0:
                gdn_mb[1, 0] = pcp_mb.rank0_query_lengths[0]
                gdn_mb[2, 0] = pcp_mb.rank0_query_lengths[1]
            else:
                gdn_mb[1, 0] = 256
                gdn_mb[2, 0] = 1024
            ex_mb.defer_final_state(gdn_mb, torch.tensor([1, 2], dtype=torch.int64))
            ex_mb.complete_deferred_transfers(defer_sync=False)
            if rank == 0:
                results["multibatch_mixed"] = (int(gdn_mb[1, 0].item()), int(gdn_mb[2, 0].item()))

            # Case 4 & 5: Target -> Draft layout handoff for 256 (FULL fallback) and 257 (SHARDED skip-gather).
            for num_rows in (256, 257):
                paged = _make_paged_metadata((num_rows,), (num_rows,))
                input_ids = torch.arange(num_rows, dtype=torch.int64)
                positions = torch.arange(num_rows, dtype=torch.int64)
                batch = _make_input_batch(input_ids, positions)
                selected_idx = num_rows - 1
                selected_t = torch.tensor([selected_idx], dtype=torch.int64)
                target_cfg = RunnerConfig(
                    device=torch.device("cpu"),
                    model_config={
                        "cp_size": 2,
                        "cp_rank": rank,
                        "instance_role": "PREFILL",
                        "enable_prefix_cache": True,
                    },
                    enable_graph=False,
                    max_seqs_per_batch=1,
                )
                target, draft = _make_stub_target_and_draft(rank)
                t_runner = EagerRunner(target.model, (_StaticPagedBuilder(paged),), target_cfg)
                d_runner = EagerRunner(draft, (_StaticPagedBuilder(paged),), target_cfg)

                t_step = PcpStepInfo(
                    allow_skip_gather=True,
                    defer_state_sync=True,
                    is_final_prefill_chunk=True,
                    selected_token_idxes=(selected_idx,),
                )
                t_out = t_runner.execute(
                    ModelInput(input_ids=input_ids, positions=positions, input_batch=batch, pcp_step_info=t_step)
                )
                if isinstance(t_out, V2ModelOutput):
                    t_hidden = t_out.hidden_states
                    t_layout = t_out.hidden_layout
                else:
                    t_hidden = t_out
                    t_layout = PcpHiddenLayout(kind="FULL")
                assert t_hidden is not None
                selected_hidden = target.select_hidden_rows(t_hidden, selected_t)

                # Reference full baseline:
                ref_t_hidden = (
                    torch.stack([input_ids.float() + 1.0] * 8, dim=-1) + positions.unsqueeze(-1).float() * 0.01
                )
                ref_selected = ref_t_hidden[selected_idx : selected_idx + 1]
                torch.testing.assert_close(selected_hidden, ref_selected)

                # Hand off actual layout from Target to Draft (matching MTPWorkerImpl + MusaExecutor).
                d_step = PcpStepInfo(
                    allow_skip_gather=True,
                    defer_state_sync=False,
                    is_final_prefill_chunk=True,
                    selected_token_idxes=(),
                )
                if isinstance(t_layout, PcpHiddenLayout) and t_layout.is_sharded:
                    d_input = ModelInput(
                        input_ids=input_ids,
                        positions=positions,
                        input_batch=batch,
                        sharded_input_embedding=ShardedEmbedding(
                            tensor=t_hidden,
                            global_rows=t_layout.global_rows,
                            row_offsets=t_layout.row_offsets,
                        ),
                        pcp_step_info=d_step,
                    )
                else:
                    d_input = ModelInput(
                        input_ids=input_ids,
                        positions=positions,
                        input_batch=batch,
                        input_embedding=t_hidden,
                        pcp_step_info=d_step,
                    )
                d_out = d_runner.execute(d_input)
                drain_pending_deferred_sync()
                d_hidden = d_out.hidden_states if isinstance(d_out, V2ModelOutput) else d_out
                assert d_hidden is not None
                ref_d_hidden = torch.stack([input_ids.float() + 2.0] * 8, dim=-1) + ref_t_hidden
                if num_rows == 256:
                    expected_d_hidden = ref_d_hidden
                else:
                    expected_d_hidden = ref_d_hidden[:256] if rank == 0 else ref_d_hidden[256:257]
                results[f"handoff_{num_rows}_r{rank}"] = (
                    t_layout.kind if isinstance(t_layout, PcpHiddenLayout) else "FULL",
                    int(t_hidden.shape[0]),
                    int(d_hidden.shape[0]),
                    float((d_hidden - expected_d_hidden).abs().max().item()),
                )
    finally:
        result_queue.put((rank, results))
        dist.destroy_process_group()


def test_gloo_cp2_non_final_sync_and_256_vs_257_target_to_draft_handoff() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        init_file = os.path.join(tmpdir, "gloo_init")
        ctx = mp.get_context("spawn")
        queue: mp.Queue = ctx.Queue()
        procs = [ctx.Process(target=_gloo_pcp_worker, args=(rank, init_file, queue)) for rank in range(2)]
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join(timeout=60)
            assert proc.exitcode == 0, f"worker exited with code {proc.exitcode}"
        results: dict[str, object] = {}
        for _ in range(2):
            _rank, part = queue.get(timeout=5)
            results.update(part)

    assert results["single_pc_False"] == (512, 512)
    assert results["single_pc_True"] == (512, 512)
    assert results["multibatch_mixed"] == (256, 1024)
    # 256 rows: falls back to FULL -> both ranks receive FULL (256 rows).
    for rank in (0, 1):
        layout_256, t_rows_256, d_rows_256, diff_256 = results[f"handoff_256_r{rank}"]
        assert layout_256 == "FULL" and t_rows_256 == 256 and d_rows_256 == 256 and diff_256 < 1e-5
    # 257 rows: skips gather -> SHARDED (0, 256, 257) -> rank 0 reuses 256 rows, rank 1 reuses 1 row.
    layout_257_r0, t_rows_257_r0, d_rows_257_r0, diff_257_r0 = results["handoff_257_r0"]
    assert layout_257_r0 == "SHARDED" and t_rows_257_r0 == 256 and d_rows_257_r0 == 256 and diff_257_r0 < 1e-5
    layout_257_r1, t_rows_257_r1, d_rows_257_r1, diff_257_r1 = results["handoff_257_r1"]
    assert layout_257_r1 == "SHARDED" and t_rows_257_r1 == 1 and d_rows_257_r1 == 1 and diff_257_r1 < 1e-5


def test_first_prefill_without_block_table_falls_back_on_both_ranks() -> None:
    meta_no_bt = _make_paged_metadata((258,), (258,), include_block_table=False)
    meta_with_bt = _make_paged_metadata((258,), (258,), include_block_table=True)
    with mock.patch.object(musa_distributed, "has_cp_group", return_value=True):
        for rank in (0, 1):
            assert (
                build_pcp_metadata(
                    num_rows=258,
                    cp_size=2,
                    cp_rank=rank,
                    instance_role="PREFILL",
                    enable_prefix_cache=False,
                    paged_metadata=meta_no_bt,
                    gdn_metadata=None,
                    step_info=PcpStepInfo(is_final_prefill_chunk=True),
                )
                is None
            )
            pcp_meta = build_pcp_metadata(
                num_rows=258,
                cp_size=2,
                cp_rank=rank,
                instance_role="PREFILL",
                enable_prefix_cache=False,
                paged_metadata=meta_with_bt,
                gdn_metadata=None,
                step_info=PcpStepInfo(is_final_prefill_chunk=True),
            )
            assert pcp_meta is not None
            assert pcp_meta.row_offsets == (0, 256, 258)
