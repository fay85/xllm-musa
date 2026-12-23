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

"""Qwen4 checkpoint partition and request-state regressions."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import asdict, replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.python.qwen3_5_test_utils import ConstantModule, StateDict, make_config
from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
from xllm.python_v2.platforms.npu.execution_metadatas.qwen4 import Qwen4Inputs
from xllm.python_v2.platforms.npu.execution_metadatas.qwen4_batch import Qwen4Batch, Qwen4MetadataBuilder
from xllm.python_v2.platforms.npu.models.qwen4.attention import IndexedAttention, rotary_phases
from xllm.python_v2.platforms.npu.models.qwen4.gated_delta_net import Qwen4GatedDeltaNet
from xllm.python_v2.platforms.npu.models.qwen4.ple import PerLayerEmbedding
from xllm.python_v2.platforms.npu.models.qwen4.weights import ParallelLoadContext, ScopedWeightLoader
from xllm.python_v2.platforms.npu.models.qwen4_moe import Qwen4DecoderLayer, Qwen4MoeModel, Qwen4Stage
from xllm.python_v2.platforms.npu.ops.attention import gdn as kernels
from xllm.python_v2.platforms.npu.ops.cache import LayerCache


def _require_npu() -> None:
    pytest.importorskip("torch_npu")
    # CPU-only suites register a torch_npu stub for metadata tests.
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")


def _require_gbsa() -> None:
    _require_npu()
    if find_spec("cann_ops_transformer_qwen4") is None:
        pytest.importorskip("cann_ops_transformer.ops.attention.generic_block_sparse_attention")


@pytest.mark.parametrize("nested", [False, True])
def test_metadata_budget_from_checkpoint(tmp_path: Path, nested: bool) -> None:
    text = {"indexer_budget": 512}
    (tmp_path / "config.json").write_text(json.dumps({"text_config": text} if nested else text), encoding="utf-8")
    assert Qwen4MetadataBuilder.from_config({"model_path": str(tmp_path)}).budget == 512


def test_qsa_union_prefill_can_recover_pages_from_slots_without_a_block_table() -> None:

    # The second request starts on a fresh page after a partial last page.
    slots = torch.tensor([12, 13, 14, 15, 4, 20, 21, 22, 23, 8, 9])
    lengths = [(5, 5), (0, 0), (6, 6)]
    layer = SimpleNamespace(budget=2048, ratio=4)
    build = IndexedAttention._union_prefill_inputs
    with set_forward_context(ForwardContext({Qwen4Inputs: Qwen4Inputs((), None)})):
        args = layer, lengths, None, slots, 4, slots, False
        result = build(*args)
        assert result is not None and result is build(*args)
        pages, visible, _ = result
        assert pages.tolist() == [[3, 1]] * 5 + [[5, 2]] * 6
        assert visible.tolist() == [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 6]
        # Continuation chunks require an actual history table.
        assert build(layer, [(11, 15)], None, slots, 4, slots, False) is None


def test_qsa_prefill_shares_request_pages_and_keeps_v1_lengths() -> None:
    from xllm.python_v2.platforms.npu.ops.attention.qsa import prepare_union_gbsa_prefill

    table = torch.tensor([[3, 1], [5, 2]], dtype=torch.int32)
    pages = SimpleNamespace(
        table=table,
        visible=torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.int32),
    )
    prepared = prepare_union_gbsa_prefill(table, [(5, 5), (2, 7)], 4, 512, pages=pages)
    assert prepared is not None and prepared.table is table
    assert prepared.cu_q.tolist() == [0, 5, 7]
    assert prepared.kv.tolist() == [5, 7]
    assert prepared.scan.shape == (1, 7)
    assert prepare_union_gbsa_prefill(table, [(5, 5), (1, 7)], 4, 512, pages=pages) is None


def test_qsa_prefill_preserves_padding_slots_for_fused_stores() -> None:
    slots = torch.tensor([-1, -1, -1, -1, 20, 21], dtype=torch.int32)
    layer = SimpleNamespace(budget=2048, ratio=4)
    with set_forward_context(ForwardContext({Qwen4Inputs: Qwen4Inputs((), None)})):
        pages, _, _ = IndexedAttention._union_prefill_inputs(layer, [(6, 6)], None, slots, 4, slots, False)
    assert pages.tolist() == [[0, 5]] * 6
    assert slots.tolist() == [-1, -1, -1, -1, 20, 21]


@pytest.mark.parametrize(("ep_size", "dp_size"), [(1, 1), (2, 1), (4, 2)])
@torch.no_grad()
def test_mtp_receives_all_residual_streams_in_eager_and_graph_execution(ep_size: int, dp_size: int) -> None:
    config = asdict(make_config(layer_types=["linear_attention"], linear_key_head_dim=128, linear_value_head_dim=128))
    tp_size = 2 if dp_size == 2 else 2 * ep_size
    config.update(
        num_speculative_tokens=3,
        world_size=tp_size * dp_size,
        tp_size=tp_size,
        dp_size=dp_size,
        dp_rank=dp_size - 1,
        ep_size=ep_size,
        ep_rank=(dp_size - 1) * tp_size,
        moe_tp_size=tp_size * dp_size // ep_size,
        enable_flashcomm1=dp_size == 2,
    )
    text = {
        "hc_count": 4,
        "hc_lowrank": 1,
        "indexer_budget": 512,
        "indexer_kv_heads": 1,
        "output_gate_type": "sigmoid",
        "ple_layer_ids": [],
        "rope_parameters": {"rope_theta": 10000, "partial_rotary_factor": 1.0, "mrope_section": [2, 3, 3]},
    }
    model = Qwen4MoeModel(config, text, torch.bfloat16, torch.device("cpu"))
    model.hyper_connection_mixer.hc_norm.weight.zero_()
    residual = torch.randn(3, 4 * model.cfg.hidden_size, dtype=torch.bfloat16)
    hidden, auxiliary = model._finalize_hidden_states(residual)
    assert hidden.shape == (3, model.cfg.hidden_size)
    torch.testing.assert_close(auxiliary, residual)
    from xllm.python_v2.model_executor.forward_context import AclGraphCaptureContext

    with set_forward_context(ForwardContext({}, graph_capture_context=AclGraphCaptureContext(capturing=True))):
        graph_hidden, graph_auxiliary = model._finalize_hidden_states(residual)
    torch.testing.assert_close(graph_hidden, hidden)
    torch.testing.assert_close(graph_auxiliary, residual)


@torch.no_grad()
def test_decoder_mega_gdn_verify_restores_checkpoint_and_preserves_ple(monkeypatch: pytest.MonkeyPatch) -> None:
    width = 4
    cfg = make_config(
        hidden_size=128,
        tp_size=1,
        layer_types=["linear_attention"],
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    text = dict(
        hc_count=1,
        hc_lowrank=1,
        ple_layer_ids=[1],
        hidden_size=128,
        ngram_size=3,
        heads_per_ngram=1,
        split_ngram_parts=1,
        eos_token_id=9,
        ple_conv_kernel_size=4,
        ple_embed_dim=4,
        rms_norm_eps=1e-6,
    )
    decoder = Qwen4DecoderLayer(cfg, text, 0, torch.bfloat16, torch.device("cpu"))
    decoder.attn_hyper_connection.hc_norm.weight.zero_()
    decoder.mlp_hyper_connection.hc_norm.weight.zero_()
    ple = decoder.ple
    ple.table = torch.zeros(1, 2, dtype=torch.bfloat16)
    ple.ngram_heads_vocab_sizes.fill_(1)
    ple.ngram_heads_offsets.zero_()
    ple.layer_multipliers.fill_(1)
    for parameter in ple.parameters():
        parameter.zero_()
    layer = decoder.linear_attn
    assert isinstance(layer, Qwen4GatedDeltaNet)
    hidden = torch.zeros(2 * width, cfg.hidden_size, dtype=torch.bfloat16)
    decoder.mlp = ConstantModule(torch.zeros_like(hidden))
    conv_dim = layer.conv_dim
    qkv = torch.arange(width * 2, dtype=torch.bfloat16)[:, None].expand(-1, conv_dim)
    z = torch.zeros(2 * width, 128, dtype=torch.bfloat16)
    layer.in_proj_qkvz = ConstantModule(torch.cat((qkv, z), dim=-1))
    layer.in_proj_ba = ConstantModule(torch.zeros(2 * width, 2, dtype=torch.bfloat16))
    layer.out_proj = torch.nn.Identity()

    conv = torch.arange(5 * 6, dtype=torch.bfloat16).view(5, 6, 1).expand(-1, -1, conv_dim).clone()
    ssm = torch.arange(5 * width, dtype=torch.float32).view(-1, 1, 1, 1).expand(-1, 1, 128, 128).clone()
    original_conv, original_ssm = conv.clone(), ssm.clone()
    batch = Qwen4Batch(
        counts=[width, width],
        lengths=None,
        read=torch.tensor([1, 0]),
        write=torch.tensor([3, 4]),
        initial=torch.tensor([True, False]),
        cu_seqlens=torch.tensor([0, width, 2 * width], dtype=torch.int32),
        accepted_offset=torch.tensor([2, 0]),
        verify_width=width,
    )
    expected_history = torch.stack((original_conv[1, 2:5], torch.zeros_like(original_conv[0, :3])))
    checkpoints = qkv.new_tensor([[7, 8, 9, 10], [1, 2, 3, 4]]).float()

    def fake_mega(
        packed: torch.Tensor,
        gate: torch.Tensor,
        _b: torch.Tensor,
        _a: torch.Tensor,
        _conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        _a_log: torch.Tensor,
        _dt_bias: torch.Tensor,
        ssm_state: torch.Tensor,
        _read: torch.Tensor,
        _write: torch.Tensor,
        accepted: torch.Tensor,
        _norm_weight: torch.Tensor,
        *,
        fla_ssm_state_layout: bool,
    ) -> torch.Tensor:
        torch.testing.assert_close(conv_state[:, :3], expected_history)
        torch.testing.assert_close(ssm_state[::width, 0, 0, 0], torch.tensor([6.0, 0.0]))
        torch.testing.assert_close(accepted, torch.ones_like(accepted))
        assert fla_ssm_state_layout
        conv_state.copy_(torch.cat((conv_state[:, 1:3], packed), dim=1))
        ssm_state.copy_(checkpoints.flatten()[:, None, None, None].expand_as(ssm_state))
        return (gate.float() * (2.0 / (1.0 + math.exp(-1.0)))).bfloat16()

    monkeypatch.setattr(kernels, "mega_gdn_mtp_decode", fake_mega, raising=False)
    states = {
        "ple_tokens": torch.full((5, width, 2), 9, dtype=torch.long),
        "ple_conv": torch.zeros(5, width, 9, cfg.hidden_size, dtype=torch.bfloat16),
        "ple_length": torch.full((5, width), -1, dtype=torch.long),
    }
    cache = LayerCache(None, None, conv=conv, ssm=ssm, request_states=states)
    Qwen4MetadataBuilder().bind_kv_caches([cache])
    with pytest.raises(ValueError, match="ple_length"):
        invalid = {**states, "ple_length": states["ple_length"][:, :1]}
        Qwen4MetadataBuilder().bind_kv_caches([replace(cache, request_states=invalid)])
    states["ple_tokens"][1, 2] = torch.tensor([11, 12])
    states["ple_conv"][1, 2].fill_(3)
    states["ple_length"][1, 2] = 12
    ids = torch.arange(2 * width)
    unused = torch.empty(0)
    with pytest.raises(ValueError, match="requires one checkpoint per verify token"):
        decoder(hidden, ids, unused, cache, replace(batch, verify_width=width - 1), unused, unused)
    actual = decoder(hidden, ids, unused, cache, batch, unused, unused)
    torch.testing.assert_close(actual, torch.ones_like(actual))
    torch.testing.assert_close(conv[:3], original_conv[:3])
    torch.testing.assert_close(ssm[: 3 * width], original_ssm[: 3 * width])
    merged = torch.cat((expected_history[:, 1:], qkv.reshape(2, width, conv_dim)), dim=1)
    torch.testing.assert_close(conv[3:], merged)
    assert states["ple_tokens"][3:].tolist() == [[[12, 0], [0, 1], [1, 2], [2, 3]], [[9, 4], [4, 5], [5, 6], [6, 7]]]
    assert states["ple_length"][3:].tolist() == [[13, 14, 15, 16], [1, 2, 3, 4]]
    assert states["ple_conv"][1, 2].eq(3).all()
    assert states["ple_conv"][3, 3, :5].eq(3).all()
    assert states["ple_conv"][3, 3, 5:].eq(0).all()
    torch.testing.assert_close(ssm[3 * width :, 0, 0, 0], checkpoints.flatten())

    # A PD prefill slot can have one GDN row and four PLE rows.
    prefill_cache = replace(cache, conv=conv[:, :3], ssm=ssm[::width])
    Qwen4MetadataBuilder().bind_kv_caches([prefill_cache])
    prefill = replace(batch, verify_width=0, accepted_offset=None, initial=torch.zeros(2, dtype=torch.bool))
    decoder.ple(hidden, ids, prefill_cache.request_states, prefill)
    assert states["ple_length"][3:].tolist() == [[4, 14, 15, 16], [4, 2, 3, 4]]


@torch.no_grad()
def test_ple_table_shards_cross_tp_boundary_and_reset_at_eos() -> None:
    config = dict(
        hidden_size=8,
        hc_count=2,
        ngram_size=3,
        heads_per_ngram=1,
        split_ngram_parts=3,
        eos_token_id=9,
        ple_conv_kernel_size=4,
        ple_embed_dim=4,
        rms_norm_eps=1e-6,
    )
    table = torch.arange(64).view(32, 2).float()
    for rank in range(2):
        module = PerLayerEmbedding(config, tp_rank=rank, tp_size=2)
        tensors = dict(module.named_parameters())
        tensors.pop("kv_proj.weight")
        tensors["key_proj.weight"] = torch.randn(16, 4)
        tensors["value_proj.weight"] = torch.randn(8, 4)
        prefix = "ple_embedding."
        tensors[prefix + "layer_multipliers"] = torch.tensor([1, 3, 5])
        tensors[prefix + "ngram_heads_vocab_sizes"] = torch.tensor([11, 17])
        tensors[prefix + "ngram_heads_offsets"] = torch.tensor([0, 11])
        for i, shard in enumerate(table.split([9, 11, 12])):
            tensors[f"{prefix}ngram_embedding.shard_{i}.weight"] = shard
        ctx = ParallelLoadContext.from_config(make_config(tp_rank=rank), rank, 2)
        module.load_weights(ScopedWeightLoader([StateDict(tensors)]), ctx)
        torch.testing.assert_close(
            module.kv_proj.weight, torch.cat([tensors["key_proj.weight"], tensors["value_proj.weight"]])
        )
        torch.testing.assert_close(module.table, table[rank * 14 : (rank + 1) * 14])
        ids = torch.tensor([1, 9, 4, 2])
        actual = module._hash(ids, torch.tensor([6, 8]))
        expected = [(a ^ (3 * b), a ^ (3 * b) ^ (5 * c)) for a, b, c in [(1, 8, 6), (9, 1, 8), (4, 9, 9), (2, 4, 9)]]
        assert actual.tolist() == [[v % 11, w % 17 + 11] for v, w in expected]


@torch.no_grad()
def test_ple_fused_batch_preserves_fork_and_speculative_checkpoints() -> None:
    _require_npu()
    torch.manual_seed(51)
    cfg = dict(
        hidden_size=128,
        hc_count=4,
        ngram_size=3,
        heads_per_ngram=8,
        split_ngram_parts=1,
        eos_token_id=9,
        ple_conv_kernel_size=4,
        ple_embed_dim=256,
        rms_norm_eps=1e-6,
    )
    cpu = PerLayerEmbedding(cfg, 0, 1).bfloat16()
    npu = PerLayerEmbedding(cfg, 0, 1).bfloat16().npu()
    tensors = {
        "key_proj.weight": torch.randn(512, 256) * 0.05,
        "value_proj.weight": torch.randn(128, 256) * 0.05,
        "conv1d.weight": torch.randn(512, 1, 4) * 0.1,
        "ple_embedding.layer_multipliers": torch.tensor([3500533234, 127000000006073, 5234064459999]),
        "ple_embedding.ngram_heads_vocab_sizes": torch.full((16,), 31),
        "ple_embedding.ngram_heads_offsets": torch.arange(16) * 31,
        "ple_embedding.ngram_embedding.shard_0.weight": torch.randn(496, 16).bfloat16(),
    }
    for name in ("norm_key", "norm_query", "norm_conv"):
        tensors[f"{name}.weight"] = torch.randn(512) * 0.1
    for layer in (cpu, npu):
        layer.load_weights(
            ScopedWeightLoader([StateDict(tensors)]), ParallelLoadContext.from_config(make_config(tp_size=1), 0, 1)
        )
    states = {
        "ple_tokens": torch.randint(1, 9, (4, 4, 2)),
        "ple_conv": torch.randn(4, 4, 9, 512).bfloat16(),
        "ple_length": torch.arange(16).view(4, 4),
    }
    device_states = {name: x.npu() for name, x in states.items()}
    for counts, width, shared in (([2, 11], 0, False), ([4, 4], 4, True), ([1, 1], 0, True)):
        # Verify and decode share a prefix that the first request overwrites.
        batch = Qwen4Batch(
            counts,
            None,
            torch.tensor([1, 1]),
            torch.tensor([1, 2]),
            torch.tensor([True, shared]),
            torch.tensor([0, counts[0], sum(counts)], dtype=torch.int32),
            torch.tensor([2, 2]) if width else None,
            width,
        )
        device_batch = replace(
            batch,
            read=batch.read.npu(),
            write=batch.write.npu(),
            initial=batch.initial.npu(),
            cu_seqlens=batch.cu_seqlens.npu(),
            accepted_offset=batch.accepted_offset.npu() if width else None,
        )
        ids = torch.arange(sum(counts), dtype=torch.int32) + 7
        hidden = torch.randn(sum(counts), 512).bfloat16()
        expected = cpu(hidden, ids, states, batch)
        actual = npu(hidden.npu(), ids.npu(), device_states, device_batch)
        torch.testing.assert_close(actual.cpu(), expected, atol=0.04, rtol=0.02)
        for name, value in states.items():
            torch.testing.assert_close(device_states[name].cpu(), value, atol=0.04, rtol=0.02)


def test_ple_host_lookup_replays_changed_indices_across_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_npu()
    from xllm.python_v2.platforms.npu.ops.triton.ple import host_lookup

    width = 128
    monkeypatch.setattr(host_lookup, "_MAX_CHUNK_BYTES", 4 * width * 2)
    source = torch.arange(9 * width).view(9, width).to(torch.bfloat16)
    ids = torch.tensor([3, 4, 8, -1, 9], device="npu")
    table = host_lookup.HostEmbeddingTable(len(source), width, ids.device)
    table.copy_rows(0, source)
    expected = torch.cat((source[[3, 4, 8]], source.new_zeros(2, width)))
    assert torch.equal(table.lookup(ids).cpu(), expected)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = table.lookup(ids)
    ids.copy_(torch.tensor([8, 0, 4, 3, 7]))
    graph.replay()
    assert torch.equal(output.cpu(), source[[8, 0, 4, 3, 7]])


@torch.no_grad()
def test_indexed_attention_chunking_preserves_partial_group_and_paged_history() -> None:
    torch.manual_seed(29)
    cfg = make_config(tp_size=1, n_heads=4, n_kv_heads=2, head_dim=8)
    text = dict(indexer_n_heads=2, indexer_head_dim=8, indexer_compress_ratio=2, indexer_budget=4)
    layer = IndexedAttention(cfg, text)
    for param in layer.parameters():
        param.uniform_(-0.2, 0.2)
    hidden = torch.randn(13, cfg.hidden_size)
    positions = torch.arange(13)
    phases = rotary_phases(positions, torch.tensor([1.0, 0.1]), [])
    table = torch.tensor([[3, 0, 2, 1]])
    slots = table[0, positions // 4] * 4 + positions % 4

    def run(counts: list[int]) -> torch.Tensor:
        cache = LayerCache(torch.zeros(4, 4, 2, 8), torch.zeros(4, 4, 2, 8), index=torch.zeros(4, 4, 1, 12))
        values = []
        start = 0
        for n in counts:
            end = start + n
            values.append(layer(hidden[start:end], phases[start:end], cache, slots[start:end], table, [(n, end)]))
            start = end
        return torch.cat(values)

    torch.testing.assert_close(run([5, 3, 4, 1]), run([13]), rtol=2e-5, atol=2e-6)
    # Two expanded verify rows share a page table but have distinct causal limits.
    cache = LayerCache(torch.zeros(4, 4, 2, 8), torch.zeros(4, 4, 2, 8), index=torch.zeros(4, 4, 1, 12))
    layer(hidden[:11], phases[:11], cache, slots[:11], table, [(11, 11)])
    actual = layer(hidden[11:], phases[11:], cache, slots[11:], table.expand(2, -1), None, torch.tensor([12, 13]))
    torch.testing.assert_close(actual, run([13])[11:], atol=2e-5, rtol=2e-5)


@torch.no_grad()
def test_qsa_prepares_sparse_pages_and_persistent_decode_metadata() -> None:
    _require_npu()

    cfg = make_config(tp_size=1, n_heads=4, n_kv_heads=1, head_dim=256)
    text = dict(indexer_n_heads=4, indexer_head_dim=128, indexer_compress_ratio=4, indexer_budget=2048)
    slots = torch.arange(2071, dtype=torch.int32, device="npu")
    args = ([(2071, 2071)], None, slots, 128, 64)
    prepared = IndexedAttention(cfg, text).prepare_prefill(*args)
    assert prepared is not None and prepared.pages is not None
    assert prepared.table.shape == (1, 17)
    assert prepared.pages.v1_table.shape == (2071, 17)
    assert prepared.pages.visible[-1].item() == 2071
    batch = SimpleNamespace(
        input_ids=slots[:1],
        num_tokens_after_padding=1,
        num_scheduled_tokens=(1,),
        num_computed_tokens=(2071,),
    )
    metadata = SimpleNamespace(is_spec_verify=False)
    assert Qwen4MetadataBuilder().allocate_persistent(batch, metadata).decode_gbsa == {}
    batch.input_ids = slots[:1].cpu()
    assert Qwen4MetadataBuilder().allocate_persistent(batch, metadata).decode_gbsa is None

    from xllm.python_v2.platforms.npu.ops.attention.qsa import has_qsa_gbsa

    if not has_qsa_gbsa():
        from xllm.python_v2.platforms.npu.models.qwen4_moe import Qwen4MoeForCausalLM

        assert prepared.indexer is None
        with pytest.raises(RuntimeError, match="GenericBlockSparseAttention"):
            Qwen4MoeForCausalLM({"device": "npu", "text_config": text})


@torch.no_grad()
def test_qsa_short_prefill_and_decode_metadata() -> None:
    _require_gbsa()

    cfg = make_config(tp_size=1, n_heads=4, n_kv_heads=1, head_dim=256)
    text = dict(indexer_n_heads=4, indexer_head_dim=128, indexer_compress_ratio=4, indexer_budget=2048)
    slots = torch.arange(2048, dtype=torch.int32, device="npu")
    attn = IndexedAttention(cfg, text)
    short = attn.prepare_prefill([(2048, 2048)], None, slots, 128, 64)
    assert short.block_shape == [1, 4] and short.mask is None
    assert short.counts[0, [0, 3, 2047]].tolist() == [0, 1, 512]
    decode = attn.prepare_short_decode(short.table, slots[6:10], width=4, limit=2048)
    assert decode.block_shape == [8, 4] and decode.counts.item() == 3
    assert decode.mask[0, 0, 5:10].tolist() == [15, 14, 12, 8, 0]


@torch.no_grad()
def test_native_qsa_partial_group_across_pages_and_verify_lengths() -> None:
    _require_gbsa()
    cfg = make_config(tp_size=1, n_heads=4, n_kv_heads=1, head_dim=256)
    layer = IndexedAttention(
        cfg, dict(indexer_n_heads=4, indexer_head_dim=128, indexer_compress_ratio=4, indexer_budget=2048)
    )
    # The fused indexer reads the RMSNorm weight directly and uses 1 + weight.
    layer.k_layernorm.to(device="npu", dtype=torch.bfloat16)
    layer.k_layernorm.weight.zero_()
    length, page = 2054, 128
    table = torch.arange(16, -1, -1, device="npu")[None]
    logical = torch.arange(length, device="npu")
    slots = table[0, logical // page] * page + logical % page
    kv = torch.zeros(17, page, 1, 256, device="npu", dtype=torch.bfloat16)
    cache = LayerCache(kv, kv.clone(), index=kv.new_zeros(17, page, 1, 192))
    raw = kv.new_ones(length, 128)
    raw[:4].zero_()
    phases = kv.new_zeros(length, 64)
    phases[:, :32] = 1
    # Make inclusion of the lowest-scoring group and the partial tail visible in the mean.
    values = kv.new_zeros(length, 1, 256)
    values[:4] = 256
    values[2048:] = 128
    cache.value.view(-1, 1, 256).index_copy_(0, slots, values)
    layer._store_npu_index(cache, slots[:2050], raw[:2050], phases[:2050])
    compressed, stride = layer._store_npu_index(cache, slots[2050:], raw[2050:], phases[2050:])
    with set_forward_context(ForwardContext({Qwen4Inputs: Qwen4Inputs((), None)})):
        actual = layer._npu_paged_attention(
            kv.new_zeros(2, 4, 256),
            kv.new_ones(2, 4, 128),
            cache,
            table.expand(2, -1),
            compressed,
            stride,
            torch.tensor([2051, 2054], device="npu", dtype=torch.int32),
        )
    # At 2051 all complete groups fit. At 2054 group zero drops out of top-512.
    expected = torch.tensor([(4 * 256 + 3 * 128) / 2051, 6 * 128 / 2050])
    torch.testing.assert_close(actual.float().cpu(), expected[:, None].expand(2, 1024), atol=0.004, rtol=0)

    from xllm.python_v2.platforms.npu.ops.attention.qsa import QsaLightningIndexer, has_qsa_lightning_indexer
    from xllm.python_v2.platforms.npu.ops.triton.qsa.compact_groups import (
        has_decode_group_sort,
        qsa_pack_decode_store_kv,
    )

    if has_decode_group_sort():
        # Decode sorts the validated range and preserves selection order beyond it.
        groups = torch.full((2, 512), -1, dtype=torch.int32, device="npu")
        groups[:, 0], groups[:, 2] = 7, 2
        visible = groups.new_tensor([4 * 262145, 4 * 262146])
        packed, counts = qsa_pack_decode_store_kv(
            groups, visible, slots[:2], values[:2], values[:2], kv.clone(), kv.clone()
        )
        assert counts.tolist() == [2, 2]
        assert packed[:, :3].tolist() == [[2, 7, -1], [7, 2, -1]]

    if has_qsa_lightning_indexer():
        # Two packed query suffixes share the same cache pages, but have
        # different causal ends and different partial-group lengths.
        pages = table.expand(2, -1).int().contiguous()
        lengths = torch.tensor([2051, 2054], dtype=torch.int32, device="npu")
        plan = QsaLightningIndexer.prepare(2, torch.arange(3, dtype=torch.int32, device="npu"), lengths, pages)
        query = kv.new_ones(2, 4, 128)
        groups = plan.select(query, compressed).cpu().sort(dim=-1).values
        expected_groups = torch.arange(512, dtype=torch.int32)
        torch.testing.assert_close(groups, torch.stack((expected_groups, expected_groups + 1)))

        # Remap the second request without moving the cache. Its lowest
        # scoring group now appears at the start of logical page one.
        address = plan.block_table.data_ptr()
        pages[1, :2] = pages[1, :2].flip(0)
        plan.refresh(lengths, pages)
        assert plan.block_table.data_ptr() == address
        groups = plan.select(query, compressed).cpu().sort(dim=-1).values
        expected = torch.cat((expected_groups[:32], expected_groups[32:] + 1))
        torch.testing.assert_close(groups, torch.stack((expected_groups, expected)))


@torch.no_grad()
def test_qsa_paged_prefill_preserves_sparse_groups_and_causal_tail() -> None:
    _require_gbsa()
    from xllm.python_v2.platforms.npu.ops.attention.qsa import GbsaRequestLayout, ShortGbsa, qsa_gbsa_prefill
    from xllm.python_v2.platforms.npu.ops.triton.qsa.prefill_pages import prepare_prefill_pages

    torch.manual_seed(9)
    page_size, head_dim = 128, 256
    key = torch.randn(18, page_size, 2, head_dim, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    query = torch.randn(5, 8, head_dim, dtype=torch.bfloat16)
    table = torch.arange(17, -1, -1, dtype=torch.int32)
    # Warm the output allocations before placing the same slots near the end
    # of a 32 MiB segment. Only the first token of page 17 is present.
    rows = 16 * page_size + 1
    slots = (table.repeat_interleave(page_size)[:rows] * page_size).npu()
    assert prepare_prefill_pages([(rows, rows)], None, slots, page_size, ratio=4, subpages=6, heads=4) is not None
    storage = torch.empty(8 * 1024 * 1024 - 128, device="npu", dtype=torch.int32)
    tail = storage[-17 * page_size :][:rows]
    tail.copy_(slots)
    prepared = prepare_prefill_pages([(rows, rows)], None, tail, page_size, ratio=4, subpages=6, heads=4)
    assert prepared is not None
    torch.testing.assert_close(prepared.table.cpu(), table[None, :17])
    torch.testing.assert_close(prepared.v1_table[-1].cpu(), table[:17] * 6 + 3)

    lengths = [1, 128, 129, 2051, 2054]
    selections = [[], [31, 0], [30, 0, 31], list(range(511, -1, -1)), list(range(1, 513))]
    groups = torch.full((len(lengths), 512), -1, dtype=torch.int32)
    expected = []
    scale = head_dim**-0.5
    for row, (length, ids) in enumerate(zip(lengths, selections, strict=True)):
        # Leave a hole before the selected groups where the row has spare capacity.
        start = int(0 < len(ids) < groups.size(1))
        groups[row, start : start + len(ids)] = torch.tensor(ids, dtype=torch.int32)
        complete, tail = divmod(length, 4)
        logical = torch.tensor([group * 4 + i for group in ids for i in range(4)] + list(range(complete * 4, length)))
        assert len(logical) == 4 * len(ids) + tail
        slots = table[logical // page_size].long() * page_size + logical % page_size
        k = key.flatten(0, 1)[slots].transpose(0, 1).float()
        v = value.flatten(0, 1)[slots].transpose(0, 1).float()
        scores = (query[row].view(2, 4, head_dim).float() @ k.transpose(1, 2)) * scale
        expected.append((scores.softmax(-1) @ v).view_as(query[row]))

    actual = qsa_gbsa_prefill(
        query.npu(),
        key.npu(),
        value.npu(),
        table[None].npu(),
        groups.npu(),
        torch.tensor(lengths, device="npu", dtype=torch.int32),
        scale,
        group_size=4,
    )
    torch.testing.assert_close(actual.cpu().float(), torch.stack(expected), atol=0.004, rtol=0.012)
    # Two queries straddle a page boundary and select different groups.
    visible = torch.tensor(lengths[1:3], device="npu", dtype=torch.int32)
    pages = table[None].npu()
    layout = replace(GbsaRequestLayout.from_visible(visible, width=2), block_table=pages)
    packed = qsa_gbsa_prefill(
        query[1:3].npu(),
        key.npu(),
        value.npu(),
        pages,
        groups[1:3].npu(),
        visible,
        scale,
        group_size=4,
        request_layout=layout,
    )
    torch.testing.assert_close(packed.cpu().float(), torch.stack(expected[1:3]), atol=0.004, rtol=0.012)

    # Both short paths include every visible key, including the new page's
    # partial group. Union must not expose token 129 to the earlier query.
    full = []
    for i, end in enumerate(lengths[1:3], 1):
        k = key[table.long()].reshape(-1, 2, head_dim)[:end].transpose(0, 1).float()
        v = value[table.long()].reshape(-1, 2, head_dim)[:end].transpose(0, 1).float()
        scores = (query[i].view(2, 4, head_dim).float() @ k.transpose(1, 2)) * scale
        full.append((scores.softmax(-1) @ v).reshape_as(query[i]))
    for decode in (False, True):
        plan = ShortGbsa.prepare(pages, layout.cu_q, layout.kv_lengths, visible, 8, 2, head_dim, 2, 256, decode=decode)
        actual = plan.forward(query[1:3].npu(), key.npu(), value.npu(), scale)
        torch.testing.assert_close(actual.cpu().float(), torch.stack(full), atol=0.004, rtol=0.012)


def test_gdn_restores_sigmoid_gate_for_prefill_and_packed_verify() -> None:
    _require_npu()
    from xllm.python_v2.platforms.npu.ops.triton.gated_delta_net import apply_sigmoid_gate, unpack_verify

    gate = torch.linspace(-8, 8, 33 * 128).bfloat16().view(33, 1, 128)
    normalized = torch.linspace(2, -2, gate.numel()).view_as(gate)
    fused = (normalized * torch.nn.functional.silu(torch.tensor(1.0))).bfloat16()
    actual = apply_sigmoid_gate(fused.npu(), gate.npu(), 1.0 + math.exp(-1.0))
    expected = normalized * gate.float().sigmoid()
    torch.testing.assert_close(actual.cpu().float(), expected, rtol=0.008, atol=1e-5)

    projection = torch.randn(8, 3088, dtype=torch.bfloat16)
    pieces = unpack_verify(projection.npu(), 2048, 8)
    for piece, ref in zip(pieces, projection.split((2048, 1024, 8, 8), -1), strict=True):
        torch.testing.assert_close(piece.cpu(), ref, rtol=0, atol=0)

    verify = gate[1:].view(2, 4, 4, 128)
    packed = torch.cat((torch.full_like(verify, -20), verify), dim=2).npu()
    z = packed[:, :, 4:]
    assert not z.is_contiguous()
    actual = apply_sigmoid_gate(fused[1:].npu().view_as(z), z, 1.0 + math.exp(-1.0))
    torch.testing.assert_close(actual.cpu().float(), expected[1:].view_as(z), rtol=0.008, atol=1e-5)


def test_qsa_rotary_reads_only_qkv_from_joined_projection() -> None:
    _require_npu()
    from xllm.python_v2.platforms.npu.ops.triton.qsa.indexed_rmsnorm_mrope import split_qkv_rmsnorm_mrope

    projected = torch.randn(16, 3200, dtype=torch.bfloat16, device="npu")
    qkv = projected[:, :2560]
    projected[:, 2560:].fill_(float("nan"))
    gamma = projected.new_zeros(256)
    phases = torch.randn(16, 64, dtype=torch.bfloat16, device="npu")
    positions = torch.arange(16, dtype=torch.int32, device="npu")

    def split(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return split_qkv_rmsnorm_mrope(
            x,
            gamma,
            gamma,
            phases,
            4,
            1,
            256,
            1e-6,
            [11, 11, 10],
            True,
            64,
            has_gate=True,
            positions=positions,
            weight_offset=1.0,
        )

    torch.testing.assert_close(split(qkv), split(qkv.contiguous()), atol=0, rtol=0)


def test_batch_keeps_read_and_write_slots_separate_for_prefix_forks() -> None:
    batch = SimpleNamespace(
        input_ids=torch.tensor([1, 2, 3]),
        is_dummy=False,
        num_scheduled_tokens=(1, 2),
        num_computed_tokens=(7, 0),
        query_start_loc=(0, 1, 3),
        num_tokens=3,
    )
    metadata = SimpleNamespace(
        linear_state_read_indices=torch.tensor([4, -1]),
        linear_state_write_indices=torch.tensor([7, 8]),
        has_initial_state=torch.tensor([True, False]),
        is_prefill=True,
        is_chunked_prefill=True,
    )
    builder = Qwen4MetadataBuilder()
    cache = LayerCache(None, None, conv=torch.empty(9, 6, 384, dtype=torch.bfloat16), ssm=torch.empty(36, 1, 128, 128))
    builder.bind_kv_caches([cache])
    result = builder.build(batch, metadata)
    prefill = result.gdn_prefill
    assert prefill is not None and prefill.num_matrices == 2
    assert prefill.conv_read.tolist() == [4, -1] and prefill.conv_write.tolist() == [7, 8]
    assert prefill.ssm_read.tolist() == [16, -1] and prefill.ssm_write.tolist() == [28, 32]
    assert prefill.unit_gate.shape == (3, 1, 128)
    assert result.lengths == [(1, 8), (2, 2)]
    assert result.initial.tolist() == [True, False]
    assert result.read.tolist() == [4, 0] and result.write.tolist() == [7, 8]


def test_prefix_verify_replays_shared_source_into_private_gdn_slots() -> None:
    _require_npu()
    builder = Qwen4MetadataBuilder.from_config(
        {"text_config": {"indexer_budget": 2048, "max_position_embeddings": 256}, "query_width": 4}
    )
    cache = LayerCache(
        None, None, conv=torch.empty(9, 6, 384, device="npu"), ssm=torch.empty(36, 1, 128, 128, device="npu")
    )
    builder.bind_kv_caches([cache])
    batch = SimpleNamespace(
        input_ids=torch.arange(8, device="npu"),
        is_dummy=False,
        num_tokens=8,
        num_tokens_after_padding=12,
        num_scheduled_tokens=(4, 4),
        num_computed_tokens=(128, 128),
    )
    metadata = SimpleNamespace(
        is_spec_verify=True,
        is_prefill=False,
        is_chunked_prefill=False,
        block_size=128,
        block_table=torch.tensor([[1, 2], [1, 3]], device="npu", dtype=torch.int32),
        kv_seq_lens=torch.tensor([132, 132], device="npu"),
        linear_state_read_indices=torch.tensor([4, 4], device="npu"),
        linear_state_write_indices=torch.tensor([7, 8], device="npu"),
        num_accepted_tokens=torch.tensor([1, 1], device="npu"),
    )
    graph = builder.allocate_persistent(batch, metadata)
    builder.update_persistent(graph, batch, metadata)
    verify = graph.gdn_verify
    assert verify is not None
    assert verify.read.tolist() == [4, 4, 0] and verify.write.tolist() == [7, 8, 0]
    metadata.linear_state_read_indices = metadata.linear_state_write_indices
    metadata.num_accepted_tokens = torch.tensor([3, 2], device="npu")
    builder.update_persistent(graph, batch, metadata)
    assert verify.read.tolist() == [7, 8, 0] and verify.accepted.tolist() == [3, 2, 1]
    assert graph.state_step(4, 0).read.tolist() == [30, 33, 0]


def test_verify_replay_resumes_each_request_at_its_accepted_checkpoint() -> None:
    builder = Qwen4MetadataBuilder(budget=4, max_model_len=16)
    batch = SimpleNamespace(
        input_ids=torch.tensor([9, 8, 7, 6]),
        num_scheduled_tokens=(2, 2),
        num_computed_tokens=(5, 8),
        num_tokens=4,
        num_tokens_after_padding=6,
        num_speculative_tokens=1,
        query_start_loc=(0, 2, 4),
        is_dummy=False,
    )
    metadata = SimpleNamespace(
        is_spec_verify=True,
        is_prefill=False,
        is_chunked_prefill=False,
        num_accepted_tokens=torch.tensor([1, 2]),
        linear_state_read_indices=torch.tensor([3, 5]),
        linear_state_write_indices=torch.tensor([7, 8]),
        block_table=torch.tensor([[5, 3, 7], [8, 4, 9]], dtype=torch.int32),
        block_size=4,
    )
    graph = builder.allocate_persistent(batch, metadata)
    builder.update_persistent(graph, batch, metadata)
    layout = graph.gbsa_request_layout
    assert layout.cu_q.tolist() == [0, 2, 4, 6]
    assert layout.kv_lengths.tolist() == [7, 10, 2]
    assert layout.block_table[:, :3].tolist() == [[5, 3, 7], [8, 4, 9], [0, 0, 0]]
    first = graph.state_step(2, 0)
    assert first.read.tolist() == [6, 11, 0]
    assert first.write.tolist() == [14, 16, 0]
    second = graph.state_step(2, 1)
    assert second.read[:2].tolist() == first.write[:2].tolist()
    assert second.write[:2].tolist() == [15, 17]
    metadata.num_accepted_tokens = torch.tensor([2, 1])
    metadata.kv_seq_lens = torch.tensor([6, 9], dtype=torch.int32)
    builder.update_persistent(graph, batch, metadata)
    assert graph.state_step(2, 0).read.tolist() == [7, 10, 0]
    assert layout.kv_lengths.tolist() == [6, 9, 2]
    eager = builder.build(batch, metadata)
    assert eager.lengths is None
    assert eager.visible.tolist() == [5, 6, 8, 9]
    torch.testing.assert_close(eager.visible, graph.visible[:4])
    assert eager.gbsa_request_layout.kv_lengths.tolist() == [6, 9]
    assert eager.gbsa_request_layout.block_table is metadata.block_table
    assert eager.state_step(2, 0).read.tolist() == [7, 10]

    # The accepted suffix already occupies a third page on device. Allocating
    # only two pages from the stale host prefix would under-size Union8.
    batch.num_computed_tokens = (4, 6)
    short = Qwen4MetadataBuilder(budget=12).build(batch, metadata)
    assert short.short_decode_limit == 12 and short.visible[-1].item() == 9
    assert short.gbsa_request_layout is None


def test_verify_graph_covers_accepted_tokens_across_page_boundary() -> None:
    builder = Qwen4MetadataBuilder(max_model_len=8192)
    batch = SimpleNamespace(
        input_ids=torch.arange(4),
        num_scheduled_tokens=(4,),
        num_computed_tokens=(4092,),
        num_tokens=4,
        num_tokens_after_padding=4,
        num_speculative_tokens=3,
        is_dummy=False,
    )
    metadata = SimpleNamespace(
        is_spec_verify=True,
        is_prefill=False,
        is_chunked_prefill=False,
        num_accepted_tokens=torch.tensor([4]),
        linear_state_read_indices=torch.tensor([1]),
        linear_state_write_indices=torch.tensor([1]),
        block_size=128,
        block_table=torch.arange(1, 33, dtype=torch.int32).view(1, -1),
        kv_seq_lens_host_values=[4096],
    )
    graph = builder.allocate_persistent(batch, metadata)
    builder.update_persistent(graph, batch, metadata)
    table = graph.gbsa_request_layout.block_table
    assert table.shape == (1, 64)
    # The scheduled prefix is unchanged while the accepted tokens move
    # the last three queries to the next page.
    metadata.block_table = torch.arange(1, 34, dtype=torch.int32).view(1, -1)
    metadata.kv_seq_lens_host_values = [4099]
    metadata.kv_seq_lens = torch.tensor([4099], dtype=torch.int32)
    builder.update_persistent(graph, batch, metadata)
    assert graph.visible.tolist() == [4096, 4097, 4098, 4099]
    assert graph.gbsa_request_layout.block_table is table and table[0, 32].item() == 33


def test_v2_qwen4_uses_request_pages_and_padding_slots_at_capture() -> None:
    from xllm.python_v2.model_executor.forward_context import get_execution_context
    from xllm.python_v2.model_executor.input_batch import InputBatch
    from xllm.python_v2.model_executor.model_input import DpExecutionContext, ModelInput
    from xllm.python_v2.model_executor.runner import RunnerConfig
    from xllm.python_v2.platforms.npu.execution_metadatas.moe import MoeMetadata
    from xllm.python_v2.platforms.npu.runners.acl_graph import AclGraphRunner
    from xllm.python_v2.registry import build_metadata_builders, get_pipeline_registration
    from xllm.python_v2.runtime import initialize_runtime

    initialize_runtime("npu")
    registration = get_pipeline_registration("npu", "qwen4_moe_text")
    resource = registration.models[0]
    config = {
        "device": "npu",
        "query_width": 4,
        "max_position_embeddings": 8192,
        "text_config": {"indexer_budget": 2048},
        "sequence_parallel_enabled": True,
        "tp_size": 2,
        "dp_size": 2,
        "num_experts": 4,
    }
    builders = build_metadata_builders(resource.metadata_builder_classes, config)
    ids = torch.arange(4)
    batch = InputBatch(ids, ids, 1, 4, (4,), (4092,), (0, 4), (False,), 4)
    metadata = SimpleNamespace(
        is_spec_verify=True,
        is_prefill=False,
        is_chunked_prefill=False,
        block_size=128,
        block_table=torch.arange(1, 33, dtype=torch.int32).reshape(1, -1),
        kv_seq_lens=torch.tensor([4096], dtype=torch.int32),
        slot_mapping=ids + 128,
        linear_state_indices=torch.tensor([3]),
        num_accepted_tokens=torch.tensor([2]),
    )
    metadata.dp_execution_token_counts = metadata.raw_dp_execution_token_counts = (4, 8)
    inputs = ModelInput(ids, ids, batch, metadata=metadata, dp_context=DpExecutionContext((4, 8), (True, True)))

    class ReadInputs(torch.nn.Module):
        graph_capture_input = staticmethod(resource.model_class.graph_capture_input)

        def forward(
            self, tokens: torch.Tensor, positions: torch.Tensor, embedding: torch.Tensor | None
        ) -> tuple[torch.Tensor, ...]:
            # Both replicas execute 8 rows at capture, all inactive until replay.
            assert not get_execution_context(MoeMetadata).active_token_mask.any()
            paging = get_execution_context(Qwen4Inputs)
            assert paging.dp_token_counts == (8, 8)
            state = get_execution_context(Qwen4Batch)
            return paging.attention.slot_mapping, state.visible, state.write, state.gbsa_request_layout.block_table

    class Capture:
        def replay(self) -> None:
            pass

    def capture(forward: Callable[[], tuple[torch.Tensor, ...]]) -> tuple[Capture, tuple[torch.Tensor, ...]]:
        output = forward()
        assert output[0].tolist() == [-1] * 8 and output[2].tolist() == [0, 0]
        return Capture(), output

    runner_config = RunnerConfig(
        torch.device("cpu"),
        model_config=config,
        enable_graph=True,
        max_seqs_per_batch=2,
        graph_capture_sizes=(8,),
        query_width=4,
    )
    graph = AclGraphRunner(ReadInputs(), builders, runner_config, capture)
    slots, visible, writes, table = graph.execute(inputs)
    assert slots.tolist() == [128, 129, 130, 131] and writes.tolist() == [3, 0]
    assert visible.tolist() == [4093, 4094, 4095, 4096]
    metadata.block_table = torch.arange(1, 34, dtype=torch.int32).reshape(1, -1)
    metadata.kv_seq_lens.fill_(4099)
    metadata.slot_mapping = ids + 256
    slots, visible, _, updated = graph.execute(inputs)
    assert slots.tolist() == [256, 257, 258, 259] and visible.tolist() == [4096, 4097, 4098, 4099]
    assert updated.data_ptr() == table.data_ptr() and updated[0, 32].item() == 33

    graph.reset_graphs()
    warm_slots, _, warm_writes, warm_table = graph.warmup(inputs)
    assert warm_slots.tolist() == [-1] * 4 and warm_writes.tolist() == [0, 0]
    slots, _, writes, replay_table = graph.execute(inputs)
    assert replay_table.data_ptr() == warm_table.data_ptr()
    assert slots.tolist() == [256, 257, 258, 259] and writes.tolist() == [3, 0]


def test_draft_uses_paged_lengths_for_tail_extend() -> None:
    builder = Qwen4MetadataBuilder(draft=True, budget=4)
    batch = SimpleNamespace(
        input_ids=torch.tensor([7, 8]),
        is_dummy=False,
        num_tokens=2,
        num_tokens_after_padding=4,
        num_reqs=2,
        num_scheduled_tokens=(1, 1),
        num_computed_tokens=(0, 0),
        query_start_loc=(0, 1, 2),
    )
    metadata = SimpleNamespace(
        is_spec_verify=False, is_prefill=False, is_chunked_prefill=False, kv_seq_lens_host_values=[3, 9]
    )
    inputs = SimpleNamespace(input_batch=batch, metadata=metadata)
    model = SimpleNamespace(is_mtp_draft=True, budget=4)
    batch.is_prefilling = (False, False)
    assert Qwen4Stage.can_execute_graph(SimpleNamespace(model=model), inputs)
    mixed = builder.build(batch, metadata)
    assert mixed.lengths == [(1, 3), (1, 9)]

    metadata.kv_seq_lens_host_values = [7, 9]
    metadata.kv_seq_lens = torch.tensor([7, 9], dtype=torch.int32)
    metadata.block_table = torch.tensor([[2, 3, 0], [4, 5, 6]], dtype=torch.int32)
    eager_sparse = builder.build(batch, metadata)
    assert eager_sparse.lengths is None
    assert eager_sparse.visible is metadata.kv_seq_lens
    graph = builder.allocate_persistent(batch, metadata)
    builder.update_persistent(graph, batch, metadata)
    assert graph.visible.tolist() == [7, 9, 1, 1]
    visible = graph.visible
    metadata.kv_seq_lens.add_(1)
    builder.update_persistent(graph, batch, metadata)
    assert graph.visible is visible
    assert visible.tolist() == [8, 10, 1, 1]
    # The Host template remains ahead of the accepted device positions.
    metadata.kv_seq_lens = torch.tensor([3, 4], dtype=torch.int32)
    assert builder.build(batch, metadata).visible is metadata.kv_seq_lens
    builder.update_persistent(graph, batch, metadata)
    assert graph.visible is visible and visible.tolist() == [3, 4, 1, 1]
    for draft in (mixed, eager_sparse, graph):
        assert draft.read.numel() == draft.write.numel() == 0
        assert draft.initial.numel() == draft.cu_seqlens.numel() == 0


@torch.inference_mode()
def test_qsa_select_meta_is_scoped_to_each_forward() -> None:
    from xllm.python_v2.platforms.npu.models.qwen4.attention import _select_meta_cached

    table = torch.tensor([[4, 5], [9, 12]], dtype=torch.int32)
    visible = torch.tensor([5126, 5603])
    args = (table, visible, 2, 6, 4, 4, table.device)

    with set_forward_context(ForwardContext({Qwen4Inputs: Qwen4Inputs((), None)})):
        warmup = _select_meta_cached(*args)
        assert _select_meta_cached(*args) is warmup

    # Capture starts with the very same buffers and contents as warmup.
    with set_forward_context(ForwardContext({Qwen4Inputs: Qwen4Inputs((), None)})):
        captured = _select_meta_cached(*args)
        assert captured is not warmup
        assert _select_meta_cached(*args) is captured
        assert _select_meta_cached(table.clone(), *args[1:]) is not captured

    layer = IndexedAttention(
        make_config(),
        dict(indexer_n_heads=4, indexer_head_dim=128, indexer_compress_ratio=4, indexer_budget=2048),
    )
    layer.draft_rows = {}
    draft_rows = layer._draft_query_rows(2, table.device)
    assert draft_rows is not None
    layer._draft_query_rows(8, table.device)
    assert layer._draft_query_rows(2, table.device) is draft_rows
    with set_forward_context(ForwardContext({Qwen4Inputs: Qwen4Inputs((), None)})):
        draft = _select_meta_cached(*args, draft_rows=draft_rows)
    assert torch.equal(draft.query_lengths, warmup.query_lengths)
    assert torch.equal(draft.weights, warmup.weights)
    assert draft_rows.cu_q[:3].tolist() == [0, 1, 2]
    table.copy_(torch.tensor([[7, 8], [15, 16]]))
    visible.copy_(torch.tensor([10928, 13988]))
    with set_forward_context(ForwardContext({Qwen4Inputs: Qwen4Inputs((), None)})):
        live = _select_meta_cached(*args, draft_rows=draft_rows)
        assert live.weights.data_ptr() == draft.weights.data_ptr()
        assert live.key_lengths.tolist() == [2732, 3497]
        assert live.block_table.tolist() == [[45, 51], [93, 99]]

    with set_forward_context(ForwardContext({Qwen4Inputs: Qwen4Inputs((), None)})):
        assert _select_meta_cached(*args) is not live


@torch.inference_mode()
def test_qsa_select_meta_replays_live_lengths_and_pages() -> None:
    _require_npu()
    from xllm.python_v2.platforms.npu.models.qwen4.attention import _select_meta_cached

    table = torch.tensor([[4, 5], [9, 12]], device="npu", dtype=torch.int32)
    visible = torch.tensor([5126, 5603], device="npu")
    args = (table, visible, 2, 6, 4, 4, table.device)

    with set_forward_context(ForwardContext({Qwen4Inputs: Qwen4Inputs((), None)})):
        for _ in range(2):
            _select_meta_cached(*args)

    graph = torch.npu.NPUGraph()
    with set_forward_context(ForwardContext({Qwen4Inputs: Qwen4Inputs((), None)})), torch.npu.graph(graph):
        meta = _select_meta_cached(*args)
        lengths, pages = meta.key_lengths.clone(), meta.block_table.clone()

    visible.copy_(torch.tensor([10928, 13988]))
    table.add_(3)
    graph.replay()
    assert torch.equal(lengths.cpu(), (visible.cpu() // 4).int())
    assert torch.equal(pages.cpu(), table.cpu() * 6 + 3)
