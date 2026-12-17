# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _has_musa() -> bool:
    return hasattr(torch, "musa") and torch.musa.is_available()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_balanced_first_rows_invariants_and_edge_cases() -> None:
    from xllm.python_v2.platforms.musa.ops.distributed.pcp_context import balanced_first_rows

    assert balanced_first_rows(256, 0, True) == 0
    assert balanced_first_rows(255, 0, False) == 0
    assert balanced_first_rows(512, 0, True) == 256
    assert balanced_first_rows(512, 0, False) == 256

    for num_rows in (512, 1024, 2048, 8192):
        for history in (0, 256, 2048):
            r0_rep = balanced_first_rows(num_rows, history, True)
            r0_norep = balanced_first_rows(num_rows, history, False)
            assert 256 <= r0_rep < num_rows and r0_rep % 256 == 0
            assert 256 <= r0_norep < num_rows and r0_norep % 256 == 0
            assert r0_norep >= r0_rep


def test_multibatch_front_lens_invariants_and_edge_cases() -> None:
    from xllm.python_v2.platforms.musa.ops.distributed.pcp_context import multibatch_front_lens

    assert multibatch_front_lens((512,), (512,), replicate_final_state=True) == ()
    assert multibatch_front_lens((96, 96), (96, 96), replicate_final_state=True) == ()

    front = multibatch_front_lens((192, 256), (192, 256), replicate_final_state=True)
    assert len(front) == 2
    assert front[0] % 64 == 0 and 192 - front[0] >= 32
    assert front[1] % 64 == 0 and 256 - front[1] >= 32

    prefix_front = multibatch_front_lens((192, 256), (512, 320), replicate_final_state=False)
    assert len(prefix_front) == 2
    assert sum(prefix_front) < 192 + 256


def test_build_pcp_context_pd_single_chunk_and_prefix_cache_max_seq_len(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("xllm.python_v2.platforms.musa.ops.distributed.communication.has_cp_group", lambda _d: True)
    from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadata, GdnStateCache
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
    from xllm.python_v2.platforms.musa.ops.distributed.pcp_context import build_pcp_context

    def _make_meta(q_len: int, kv_len: int) -> tuple[PagedAttentionMetadata, GdnMetadata]:
        k_cache = torch.zeros(16, 64, 2, 64, dtype=torch.bfloat16)
        v_cache = torch.zeros_like(k_cache)
        paged = PagedAttentionMetadata(
            caches={1: (k_cache, v_cache)},
            slot_mapping=torch.arange(kv_len - q_len, kv_len, dtype=torch.int32),
            block_table=torch.arange(16, dtype=torch.int32).unsqueeze(0),
            kv_seq_lens=torch.tensor([kv_len], dtype=torch.int32),
            cu_seqlens=torch.tensor([0, q_len], dtype=torch.int32),
            query_lengths=(q_len,),
            kv_lengths=(kv_len,),
            max_query_len=q_len,
            max_seq_len=kv_len,
            is_prefill=True,
            is_graph=False,
        )
        gdn = GdnMetadata(
            state_caches={0: GdnStateCache(torch.zeros(4, 4, 8), torch.zeros(4, 2, 4, 4), 1)},
            read_state_indices=torch.tensor([1 if kv_len > q_len else 0], dtype=torch.int32),
            write_state_indices=torch.tensor([1], dtype=torch.int32),
            has_initial_state=torch.tensor([kv_len > q_len], dtype=torch.bool),
            cu_seqlens=torch.tensor([0, q_len], dtype=torch.int32),
            is_prefill=True,
            write_state_ids_host_values=(1,),
        )
        return paged, gdn

    # PD PREFILL single-chunk without prefix cache skips both final and live state replication.
    paged_fresh, gdn_fresh = _make_meta(512, 512)
    ctx_pd = build_pcp_context(
        num_rows=512,
        cp_size=2,
        cp_rank=0,
        instance_role="PREFILL",
        enable_prefix_cache=False,
        max_tokens_per_chunk_for_prefill=2048,
        paged_metadata=paged_fresh,
        gdn_metadata=gdn_fresh,
    )
    assert ctx_pd is not None
    assert ctx_pd.replicate_final_state is False
    assert ctx_pd.replicate_live_gdn_state is False

    # PD PREFILL single-chunk with prefix cache replicates final state (for future hits), skips live GDN.
    ctx_pd_pc = build_pcp_context(
        num_rows=512,
        cp_size=2,
        cp_rank=1,
        instance_role="PREFILL",
        enable_prefix_cache=True,
        max_tokens_per_chunk_for_prefill=2048,
        paged_metadata=paged_fresh,
        gdn_metadata=gdn_fresh,
    )
    assert ctx_pd_pc is not None
    assert ctx_pd_pc.replicate_final_state is True
    assert ctx_pd_pc.replicate_live_gdn_state is False

    # Regression check: non-chunked prefix cache must set local.max_seq_len == local_kv_len (history + end).
    paged_prefix, gdn_prefix = _make_meta(512, 640)
    for rank, expected_kv in ((0, 128 + 256), (1, 640)):
        ctx_prefix = build_pcp_context(
            num_rows=512,
            cp_size=2,
            cp_rank=rank,
            instance_role="DEFAULT",
            enable_prefix_cache=True,
            max_tokens_per_chunk_for_prefill=2048,
            paged_metadata=paged_prefix,
            gdn_metadata=gdn_prefix,
        )
        assert ctx_prefix is not None
        assert ctx_prefix.local_paged_metadata.kv_lengths == (expected_kv,)
        assert ctx_prefix.local_paged_metadata.max_seq_len == expected_kv


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_multi_tensor_pack_and_unpack_bytes_musa() -> None:
    import xllm_export  # noqa: F401

    device = torch.device("musa:0")
    torch.manual_seed(7)
    srcs = [
        torch.randn(1, 4, 3, 128, dtype=torch.bfloat16, device=device).contiguous(),
        torch.randn(1, 4, 3, 128, dtype=torch.bfloat16, device=device).contiguous(),
        torch.randn(1, 4, 3, 128, dtype=torch.bfloat16, device=device).contiguous(),
    ]
    nbytes = srcs[0].numel() * srcs[0].element_size()
    packed = torch.empty((len(srcs), nbytes), dtype=torch.uint8, device=device)
    assert torch.ops.xllm_ops.multi_tensor_pack_bytes(srcs, packed)

    dsts = [torch.empty_like(s) for s in srcs]
    assert torch.ops.xllm_ops.multi_tensor_unpack_bytes(packed, dsts)
    for src, dst in zip(srcs, dsts, strict=True):
        torch.testing.assert_close(dst, src, rtol=0, atol=0)


def test_runtime_distributed_groups_cp_and_executor_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python.distributed import collectives as legacy_collectives
    from xllm.python_v2 import python_v2_executor
    from xllm.python_v2.platforms.musa import executor as musa_executor

    fake_tp = object()
    fake_cp = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    monkeypatch.setattr(
        python_v2_executor,
        "_runtime_distributed_groups",
        python_v2_executor._runtime_distributed_groups,
    )
    from xllm.python import distributed as legacy_distributed

    monkeypatch.setattr(legacy_distributed, "tp_group", lambda device: fake_tp)
    monkeypatch.setattr(
        legacy_collectives,
        "named_group",
        lambda name, device: fake_cp if name == "cp" else None,
    )
    groups = python_v2_executor._runtime_distributed_groups({"device": "cpu"})
    assert groups["tp"] is fake_tp
    assert groups["cp"] is fake_cp

    monkeypatch.setattr(
        musa_executor.ModelExecutor,
        "from_model",
        lambda *args, **kwargs: SimpleNamespace(models={"main": torch.nn.Identity()}),
    )
    from xllm.python_v2.platforms.musa.ops.distributed import communication as musa_comm

    monkeypatch.setattr(musa_comm, "_GROUPS", {})

    exec_cp2 = musa_executor.MusaExecutor(
        torch.nn.Identity(),
        {"device": "cpu", "max_tokens_per_batch": 64, "dp_size": 1, "cp_size": 2, "cp_rank": 0},
        4,
        distributed_groups={"cp": fake_cp},
    )
    assert exec_cp2._kv_caches == ()

    with pytest.raises(NotImplementedError, match="cp_size 1 or 2 only"):
        musa_executor.MusaExecutor(
            torch.nn.Identity(),
            {"device": "cpu", "max_tokens_per_batch": 64, "dp_size": 1, "cp_size": 4, "cp_rank": 0},
            4,
            distributed_groups={"cp": SimpleNamespace(rank=lambda: 0, size=lambda: 4)},
        )


def _qwen3_5_cp_cfg(*, cp_size: int, cp_rank: int, device: torch.device) -> dict[str, object]:
    return {
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 512,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000.0,
        "rope_parameters": {"mrope_section": [11, 11, 10], "mrope_interleaved": True},
        "max_position_embeddings": 4096,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "attn_output_gate": True,
        "tp_size": 1,
        "tp_rank": 0,
        "dp_size": 1,
        "dp_rank": 0,
        "cp_size": cp_size,
        "cp_rank": cp_rank,
        "instance_role": "DEFAULT",
        "enable_prefix_cache": True,
        "max_tokens_per_chunk_for_prefill": 2048,
        "dtype": "bfloat16",
        "device": str(device),
    }


def _cp2_qwen3_5_worker(rank: int, world_size: int, port: int) -> None:
    import torch_musa  # noqa: F401
    import xllm_export  # noqa: F401

    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadata, GdnStateCache
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
    from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5Config, Qwen3_5Model
    from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed

    torch.musa.set_device(rank)
    device = torch.device("musa", rank)
    dist.init_process_group(
        backend="mccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    distributed.register_group("cp", dist.group.WORLD, device=device)
    try:
        torch.manual_seed(1234)
        ref_model = Qwen3_5Model(
            Qwen3_5Config.from_dict(_qwen3_5_cp_cfg(cp_size=1, cp_rank=0, device=device)),
            torch.bfloat16,
            device,
        )
        cp_model = Qwen3_5Model(
            Qwen3_5Config.from_dict(_qwen3_5_cp_cfg(cp_size=2, cp_rank=rank, device=device)),
            torch.bfloat16,
            device,
        )
        with torch.no_grad():
            for name, p in ref_model.named_parameters():
                if "A_log" in name or "dt_bias" in name or name.endswith(".bias"):
                    p.zero_()
                elif "norm" in name:
                    p.fill_(0.1)
                else:
                    p.normal_(mean=0.0, std=0.02)
            for name, p in cp_model.named_parameters():
                p.copy_(ref_model.state_dict()[name])

        def _run_case(
            *,
            q_lens: tuple[int, ...],
            kv_lens: tuple[int, ...],
            kv_dtype: torch.dtype,
            use_mrope: bool,
        ) -> None:
            num_rows = sum(q_lens)
            total_slots = 1024
            block_size = 64
            num_blocks = 16
            batch_size = len(q_lens)
            seq_idx = 0

            torch.manual_seed(400 + num_rows + (1 if kv_dtype == torch.float8_e4m3fn else 0))
            input_ids = torch.randint(0, 512, (num_rows,), dtype=torch.int32, device=device)
            if use_mrope:
                base_pos = torch.cat(
                    [torch.arange(kv - q, kv, device=device) for q, kv in zip(q_lens, kv_lens, strict=True)]
                )
                positions = torch.stack((base_pos, base_pos + 1, base_pos + 2), dim=0).contiguous()
            else:
                positions = torch.cat(
                    [torch.arange(kv - q, kv, device=device) for q, kv in zip(q_lens, kv_lens, strict=True)]
                )

            slots: list[int] = []
            block_table = torch.zeros(batch_size, num_blocks // batch_size, dtype=torch.int32, device=device)
            blocks_per_seq = num_blocks // batch_size
            for b, (q, kv) in enumerate(zip(q_lens, kv_lens, strict=True)):
                base_block = b * blocks_per_seq
                block_table[b] = torch.arange(base_block, base_block + blocks_per_seq, dtype=torch.int32, device=device)
                base_slot = base_block * block_size
                slots.extend(range(base_slot + (kv - q), base_slot + kv))

            cu = [0]
            for q in q_lens:
                cu.append(cu[-1] + q)

            slot_mapping = torch.tensor(slots, dtype=torch.int32, device=device)
            cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
            kv_seq_lens = torch.tensor(kv_lens, dtype=torch.int32, device=device)

            init_k = torch.randn(num_blocks, block_size, 2, 256, dtype=torch.bfloat16, device=device) * 0.1
            init_v = torch.randn(num_blocks, block_size, 2, 256, dtype=torch.bfloat16, device=device) * 0.1
            if kv_dtype == torch.float8_e4m3fn:
                init_k = init_k.to(kv_dtype)
                init_v = init_v.to(kv_dtype)

            init_conv = torch.randn(batch_size + 2, 3, 1024, dtype=torch.bfloat16, device=device) * 0.1
            init_ssm = torch.randn(batch_size + 2, 4, 128, 128, dtype=torch.float32, device=device) * 0.05
            has_hist = tuple(kv > q for q, kv in zip(q_lens, kv_lens, strict=True))
            read_ids = tuple(b + 1 if h else 0 for b, h in enumerate(has_hist))
            write_ids = tuple(b + 1 for b in range(batch_size))

            def run_once(
                model: Qwen3_5Model,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                k_cache = init_k.clone()
                v_cache = init_v.clone()
                conv_state = init_conv.clone()
                ssm_state = init_ssm.clone()
                paged = PagedAttentionMetadata(
                    caches={1: (k_cache, v_cache)},
                    slot_mapping=slot_mapping,
                    block_table=block_table,
                    kv_seq_lens=kv_seq_lens,
                    cu_seqlens=cu_seqlens,
                    query_lengths=q_lens,
                    kv_lengths=kv_lens,
                    max_query_len=max(q_lens),
                    max_seq_len=max(kv_lens),
                    is_prefill=True,
                    is_graph=False,
                )
                gdn = GdnMetadata(
                    state_caches={0: GdnStateCache(conv_state, ssm_state, 1)},
                    read_state_indices=torch.tensor(read_ids, dtype=torch.int32, device=device),
                    write_state_indices=torch.tensor(write_ids, dtype=torch.int32, device=device),
                    has_initial_state=torch.tensor(has_hist, dtype=torch.bool, device=device),
                    cu_seqlens=cu_seqlens,
                    is_prefill=True,
                    write_state_ids_host_values=write_ids,
                )
                with (
                    torch.no_grad(),
                    set_forward_context(
                        ForwardContext(execution_contexts={PagedAttentionMetadata: paged, GdnMetadata: gdn})
                    ),
                ):
                    out = model(input_ids, positions)
                    assert isinstance(out, torch.Tensor)
                return out, k_cache, v_cache, conv_state, ssm_state

            ref_out, ref_k, ref_v, ref_conv, ref_ssm = run_once(ref_model)
            cp_out, cp_k, cp_v, cp_conv, cp_ssm = run_once(cp_model)

            assert torch.all(torch.isfinite(ref_out))
            assert torch.all(torch.isfinite(cp_out))
            atol = 3e-2 if kv_dtype == torch.float8_e4m3fn else 2e-2
            rtol = 2e-2
            torch.testing.assert_close(cp_out, ref_out, rtol=rtol, atol=atol)
            for s in slots:
                blk, off = divmod(s, block_size)
                torch.testing.assert_close(cp_k[blk, off].float(), ref_k[blk, off].float(), rtol=rtol, atol=atol)
                torch.testing.assert_close(cp_v[blk, off].float(), ref_v[blk, off].float(), rtol=rtol, atol=atol)
            for wid in write_ids:
                torch.testing.assert_close(cp_conv[wid], ref_conv[wid], rtol=rtol, atol=atol)
                torch.testing.assert_close(cp_ssm[wid], ref_ssm[wid], rtol=rtol, atol=atol)
            del seq_idx, total_slots

        # (a) Single-sequence fresh prefill BF16 KV
        _run_case(q_lens=(512,), kv_lens=(512,), kv_dtype=torch.bfloat16, use_mrope=False)
        # (b) Single-sequence fresh prefill FP8 KV
        _run_case(q_lens=(512,), kv_lens=(512,), kv_dtype=torch.float8_e4m3fn, use_mrope=False)
        # (c) Single-sequence non-chunked prefix cache hit
        _run_case(q_lens=(512,), kv_lens=(640,), kv_dtype=torch.bfloat16, use_mrope=False)
        # (d) Multi-sequence batch prefill
        _run_case(q_lens=(192, 256), kv_lens=(192, 256), kv_dtype=torch.bfloat16, use_mrope=False)
        # (e) 2D mRoPE positions
        _run_case(q_lens=(512,), kv_lens=(512,), kv_dtype=torch.bfloat16, use_mrope=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _has_musa() or torch.musa.device_count() < 2, reason="2+ MUSA GPUs required")
def test_qwen3_5_model_cp2_equivalence_musa() -> None:
    mp.spawn(_cp2_qwen3_5_worker, args=(2, _free_port()), nprocs=2, join=True)


def test_pcp_final_chunk_disables_gdn_live_replication() -> None:
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
    from xllm.python_v2.platforms.musa.ops.distributed import communication as pcp_comm
    from xllm.python_v2.platforms.musa.ops.distributed.pcp_context import build_pcp_context

    orig_has_cp = pcp_comm.has_cp_group
    pcp_comm.has_cp_group = lambda _dev: True
    try:
        paged = PagedAttentionMetadata(
            caches={},
            slot_mapping=torch.arange(512, dtype=torch.int32),
            block_table=torch.zeros((1, 8), dtype=torch.int32),
            kv_seq_lens=torch.tensor((512,), dtype=torch.int32),
            cu_seqlens=torch.tensor((0, 512), dtype=torch.int32),
            query_lengths=(512,),
            kv_lengths=(512,),
            max_query_len=512,
            max_seq_len=512,
            is_prefill=True,
            is_graph=False,
        )
        ctx_mid = build_pcp_context(
            num_rows=512,
            cp_size=2,
            cp_rank=0,
            instance_role="PREFILL",
            enable_prefix_cache=True,
            max_tokens_per_chunk_for_prefill=512,
            paged_metadata=paged,
            gdn_metadata=None,
            is_final_prefill_chunk=False,
        )
        assert ctx_mid is not None and ctx_mid.replicate_live_gdn_state is True
        ctx_final = build_pcp_context(
            num_rows=512,
            cp_size=2,
            cp_rank=0,
            instance_role="PREFILL",
            enable_prefix_cache=True,
            max_tokens_per_chunk_for_prefill=512,
            paged_metadata=paged,
            gdn_metadata=None,
            is_final_prefill_chunk=True,
        )
        assert ctx_final is not None and ctx_final.replicate_live_gdn_state is False
    finally:
        pcp_comm.has_cp_group = orig_has_cp


def test_pcp_gather_selected_and_deferred_sync_mocked() -> None:
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
    from xllm.python_v2.platforms.musa.ops.distributed import communication as pcp_comm
    from xllm.python_v2.platforms.musa.ops.distributed.pcp_context import (
        PcpContext,
        drain_pending_deferred_sync,
    )

    orig_broadcast = pcp_comm.cp_broadcast

    class _FakeWork:
        def __init__(self) -> None:
            self.waited = False

        def wait(self) -> None:
            self.waited = True

    def _fake_broadcast(tensor: torch.Tensor, src: int, *, device: torch.device, async_op: bool = False):
        if src == 1:
            tensor.fill_(float(7 + src))
        else:
            tensor.fill_(3.0)
        return _FakeWork() if async_op else None

    pcp_comm.cp_broadcast = _fake_broadcast
    try:
        paged = PagedAttentionMetadata(
            caches={},
            slot_mapping=torch.arange(6, dtype=torch.int32),
            block_table=None,
            kv_seq_lens=torch.tensor((6,), dtype=torch.int32),
            cu_seqlens=torch.tensor((0, 6), dtype=torch.int32),
            query_lengths=(6,),
            kv_lengths=(6,),
            max_query_len=6,
            max_seq_len=6,
            is_prefill=True,
            is_graph=False,
        )
        ctx = PcpContext(
            cp_rank=0,
            cp_size=2,
            batch_size=1,
            is_batch=False,
            row_offsets=(0, 3, 6),
            rank0_seq_ends=(),
            max_rows=3,
            replicate_final_state=True,
            replicate_live_gdn_state=True,
            global_slot_mapping=torch.arange(6, dtype=torch.int32),
            local_paged_metadata=paged,
            local_gdn_metadata=None,
        )
        local_h = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        sel = ctx.gather_selected_rows(local_h, [1, 5])
        assert tuple(sel.shape) == (2, 2)
        assert torch.all(sel[0] == 3.0)
        assert torch.all(sel[1] == 8.0)

        from xllm.python_v2.platforms.musa.ops.distributed import pcp_context as pcp_mod

        orig_reshape = pcp_mod.reshape_paged_cache
        writes: list[tuple[torch.Tensor, torch.Tensor]] = []

        def _fake_reshape(slots, keys, values, k_cache, v_cache):
            writes.append((slots.clone(), keys.clone()))
            for i, s in enumerate(slots.tolist()):
                blk, off = divmod(s, k_cache.shape[1])
                k_cache[blk, off].copy_(keys[i])
                v_cache[blk, off].copy_(values[i])

        pcp_mod.reshape_paged_cache = _fake_reshape
        try:
            k_cache = torch.zeros((2, 4, 1, 2), dtype=torch.float32)
            v_cache = torch.zeros((2, 4, 1, 2), dtype=torch.float32)
            kv_rows = torch.ones((3, 4), dtype=torch.float32)
            ctx._deferred_kv.append(pcp_mod._DeferredKv(kv_rows, k_cache, v_cache, 1, 2, False))
            state_cache = torch.zeros((3, 2), dtype=torch.float32)
            ctx.defer_final_state(state_cache, torch.tensor([1], dtype=torch.int32))
            out = ctx.finish_state_only(local_h, defer_sync=True)
            assert out is local_h
            assert len(writes) == 0
            drain_pending_deferred_sync()
            assert len(writes) == 1
            assert torch.all(k_cache[0, 3] == 8.0)
            assert torch.all(v_cache[1, 1] == 8.0)
            assert torch.all(state_cache[1] == 8.0)
        finally:
            pcp_mod.reshape_paged_cache = orig_reshape
    finally:
        pcp_comm.cp_broadcast = orig_broadcast
