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

"""V4.1 source ownership, global transport admission and unchanged decode."""

from copy import copy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from xllm.python import distributed, kernels
from xllm.python.layers.sequence_parallel import sp_shard
from xllm.python.layers.sequence_parallel_metadata import EpSpTokenLayout, SpMetadata
from xllm.python.model_executor.forward_context import ForwardContext, forward_context
from xllm.python.models.deepseek_v41 import (
    DeepseekV41Config,
    DeepseekV41W8A8MoE,
    _eplv2_prefill_step,
    _validate_eplv2,
)


def _config(rank: int = 0) -> DeepseekV41Config:
    dp, tp = divmod(rank, 2)
    return DeepseekV41Config(
        expert_parallel_degree=2,
        tp_size=2,
        tp_rank=tp,
        dp_size=2,
        dp_rank=dp,
        ep_size=4,
        ep_rank=rank,
        n_routed_experts=4,
    )


def _moe(cfg: DeepseekV41Config) -> DeepseekV41W8A8MoE:
    cfg = replace(cfg, hidden_size=16, moe_intermediate_size=8, n_activated_experts=2, n_hash_layers=0)
    return DeepseekV41W8A8MoE(cfg, 0, torch.bfloat16, torch.device("cpu"))


def _context(raw: tuple[int, int], flags: tuple[int, int]) -> ForwardContext:
    metadata = SimpleNamespace(
        raw_dp_execution_token_counts=raw,
        dp_execution_token_counts=tuple(max(1, n) for n in raw),
        dp_is_decode=flags,
        is_spec_verify=False,
    )
    return ForwardContext(None, torch.device("cpu"), metadata, [])


@pytest.mark.parametrize(
    "changes",
    [
        dict(cp_size=2),
        dict(moe_tp_size=2),
        dict(ep_size=1),
        dict(ep_rank=1),
        dict(n_routed_experts=5),
        dict(expert_parallel_degree=3),
    ],
)
def test_unsupported_eplv2_fails_before_collectives(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="V4.1"):
        _validate_eplv2(replace(_config(), **changes), "ascend")


def test_eplv2_requires_ascend_and_static_experts() -> None:
    _validate_eplv2(_config(), "ascend")
    _validate_eplv2(replace(_config(), enable_dsa_cp=True), "ascend")
    pcp = DeepseekV41Config.from_dict(
        dict(enable_mega_moe=True, weight_quant_method="ascend_int4", quantize_type="W4A8_DYNAMIC", moe_weight_bits=4),
        dict(cp_size=2, tp_size=1, dp_size=2, ep_size=4, expert_parallel_degree=2),
    )
    _validate_eplv2(pcp, "ascend")
    for invalid in (
        replace(pcp, quantize_type="w4a8"),
        replace(pcp, weight_quant_method=""),
        replace(pcp, weight_quant_method="ascend_int8"),
        replace(pcp, moe_weight_bits=8),
        replace(pcp, dcp_size=2),
        replace(pcp, enable_dsa_cp=True),
        replace(pcp, enable_flashcomm1=True),
        replace(pcp, expert_parallel_degree=0),
    ):
        with pytest.raises(ValueError, match="PCP MegaMoE"):
            _validate_eplv2(invalid, "ascend")
    for mode, eplb in (("none", False), ("fp8", False), ("ascend", True)):
        with pytest.raises(ValueError, match="V4.1 EPLv2"):
            _validate_eplv2(_config(), mode, eplb)


def test_w4a8_idle_ep_rank_preserves_unpacked_hidden_width(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python.kernels_npu import moe
    from xllm.python.models.deepseek_v4 import DeepseekV4MoE

    module = _moe(_config())
    cfg = module.cfg
    module.w4a8_dynamic = True
    module.experts_w13.data = torch.empty(1, 16, 2, dtype=torch.int32)
    module.experts_w2.data = torch.empty(1, 8, 2, dtype=torch.int32)
    module.experts_w13_scale = torch.ones(1, 1, 16, dtype=torch.int64)
    module.experts_w2_scale = torch.ones_like(module.experts_w13_scale)
    module.experts_w13_scale_bias = torch.zeros(1, 16)
    module.experts_w2_scale_bias = torch.zeros(1, 16)

    # All peers are idle. Loop back only the transport padding, exercising
    # the actual AllToAllV validation, empty expert computation and combine.
    def loopback(out: torch.Tensor, value: torch.Tensor, **kwargs: object) -> None:
        if value.dtype == torch.bfloat16:
            assert value.shape == (cfg.ep_size, cfg.hidden_size)
        out.copy_(value)

    group = torch.distributed.ProcessGroup(cfg.ep_rank, cfg.ep_size)
    monkeypatch.setattr(distributed, "moe_ep_group", lambda device: group, raising=False)
    monkeypatch.setattr(kernels, "ep_moe_quantized_alltoall", moe.ep_moe_quantized_alltoall, raising=False)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", loopback)
    hidden = torch.ones(1, 16, dtype=torch.bfloat16)
    weights = torch.tensor([[0.25, 0.75]])
    indices = torch.tensor([[0, 3]])
    mask = torch.tensor([False])
    output = module._dispatch_alltoall(hidden, weights, indices, mask)
    torch.testing.assert_close(output, torch.zeros_like(hidden))

    # Simulate capacity beyond the counts. Only the valid prefix is written.
    def gmm(**kwargs: torch.Tensor) -> torch.Tensor:
        rows = kwargs["x"].shape[0]
        result = torch.full((rows, 16), float("nan"), dtype=torch.bfloat16)
        result[: int(kwargs["group_list"].sum())] = 12
        return result

    def quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert torch.isfinite(x).all()
        expected = torch.zeros_like(x)
        expected[: int(counts.sum())] = torch.nn.functional.silu(torch.tensor(10.0)) * 10
        torch.testing.assert_close(x, expected)
        return x.to(torch.int8), torch.ones(x.shape[0])

    monkeypatch.setattr(moe, "_group_gemm", gmm)
    monkeypatch.setattr(moe.torch_npu, "npu_silu", torch.nn.functional.silu, raising=False)
    monkeypatch.setattr(kernels, "dynamic_quant", quantize, raising=False)
    params = (
        module.experts_w13,
        module.experts_w2,
        module.experts_w13_scale,
        module.experts_w2_scale,
        module.experts_w13_scale_bias,
        module.experts_w2_scale_bias,
        10.0,
    )
    x = torch.zeros(3, 16, dtype=torch.int8)
    scales = torch.ones(3)
    counts = torch.tensor([1])
    eager = moe.mc2_w4a8_experts(x, scales, counts, *params)
    assert eager.shape == x.shape and eager.dtype == hidden.dtype
    assert (eager[0] == 12).all() and not eager[1:].count_nonzero()
    with forward_context(ForwardContext(None, x.device, SimpleNamespace(), [], execution_state=SimpleNamespace())):
        torch.testing.assert_close(moe.mc2_w4a8_experts(x, scales, counts, *params), eager)
        assert not moe.mc2_w4a8_experts(x, scales, counts.zero_(), *params).count_nonzero()
    assert not moe.mc2_w4a8_experts(x, scales, counts, *params).count_nonzero()
    assert moe.mc2_w4a8_experts(x[:0], scales[:0], counts, *params).shape == (0, cfg.hidden_size)

    prepare = MagicMock()
    monkeypatch.setattr(DeepseekV4MoE, "process_weights_after_loading", prepare)
    mixed = _moe(replace(cfg, cp_size=2, tp_size=1))
    mixed._eplv2_mega_moe_enabled = True
    with pytest.raises(ValueError, match="W4A8 expert weights in every layer"):
        mixed.process_weights_after_loading()
    prepare.assert_not_called()
    module._eplv2_mega_moe_enabled = True
    module.experts_w2_scale = module.experts_w2_scale.expand(-1, 2, -1)
    with pytest.raises(ValueError, match="per-channel"):
        module.process_weights_after_loading()
    module.experts_w2_scale = params[3]
    module.experts_w2_scale_bias = torch.zeros(1, 2)
    with pytest.raises(ValueError, match="scale biases"):
        module._dispatch_alltoall(hidden, weights, indices, mask)


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize(
    "raw,flags,expected",
    [
        ((7, 0), (0, 1), True),
        ((0, 7), (1, 0), True),
        ((7, 1), (0, 1), True),
        ((1, 7), (1, 0), True),
        ((1, 0), (1, 0), False),
        ((0, 0), (0, 0), False),
        ((1, 1), (1, 1), False),
    ],
)
def test_transport_decision_matches_on_all_peers(
    rank: int, raw: tuple[int, int], flags: tuple[int, int], expected: bool
) -> None:
    context = _context(raw, flags)
    with forward_context(context):
        assert _eplv2_prefill_step(_config(rank)) == expected
    with forward_context(replace(context, acl_graph=object())):
        assert not _eplv2_prefill_step(_config(rank))


@pytest.mark.parametrize("raw", [(7, 3), (7, 0), (0, 7), (1, 1)])
@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("fc1", [False, True])
@pytest.mark.parametrize("mega_capacity", [0, 1, 8])
@pytest.mark.parametrize("execution_padding", [0, 5])
@pytest.mark.parametrize("ffn_combine", [False, True])
def test_source_rows_are_dispatched_once_and_shared_expert_is_not_reduced(
    raw: tuple[int, int],
    rank: int,
    fc1: bool,
    mega_capacity: int,
    execution_padding: int,
    ffn_combine: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _config(rank)
    context = _context(raw, (0, 0))
    context.metadata.dp_execution_token_counts = tuple(max(1, n) + execution_padding for n in raw)
    dispatch_rows = (max(context.metadata.dp_execution_token_counts) + cfg.tp_size - 1) // cfg.tp_size
    rows = context.metadata.dp_execution_token_counts[cfg.dp_rank]
    hidden = torch.arange(rows * 3, dtype=torch.float32).reshape(rows, 3) / 32 + 1
    ep = EpSpTokenLayout.from_token_counts(
        context.metadata.dp_execution_token_counts,
        raw,
        tp_size=2,
        tp_rank=cfg.tp_rank,
        dp_size=2,
        dp_rank=cfg.dp_rank,
        compacted=True,
    )
    layout = SpMetadata.from_execution_rows(rows, 2, cfg.tp_rank, ep_layout=ep)
    source = sp_shard(hidden, layout)
    module = _moe(cfg)
    module._eplv2_mega_moe_enabled = mega_capacity > 0
    module._mega_moe_num_max_tokens_per_rank = mega_capacity
    module._eplv2_ffn_combine_enabled = ffn_combine
    module.shared_expert_gate_is_loaded = False
    module._run_shared_experts = lambda value: value * 0.125

    def route(value: torch.Tensor, norm: nn.Module | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert norm is not None
        normalized = norm(value)
        weights = torch.tensor([0.25, 0.75]).expand(value.shape[0], 2)
        indices = torch.tensor([0, 3], dtype=torch.int32).expand(value.shape[0], 2)
        return normalized, weights, indices

    module._w8a8_bias_topk = route
    calls = []

    def assert_route(value: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> None:
        torch.testing.assert_close(value[: source.shape[0]], source * 2)
        expected_weights = value.new_tensor([0.25, 0.75]).expand(source.shape[0], 2)
        torch.testing.assert_close(weights[: source.shape[0]], expected_weights)
        assert indices[: source.shape[0]].tolist() == [[0, 3]] * source.shape[0]

    def experts(
        value: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor, *args: object, **kwargs: object
    ) -> torch.Tensor:
        calls.append(value)
        # Remote experts retain their full router weights until dispatch.
        assert_route(value, weights, indices)
        mask = kwargs["x_active_mask"]
        assert mask.tolist() == [i < ep.active_rows for i in range(layout.local_rows)]
        return value * (0.25 + 0.75 * 4)

    monkeypatch.setattr(kernels, "ep_moe_quantized_alltoall", experts, raising=False)

    def mega_experts(
        context: torch.Tensor,
        value: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
        *args: object,
        **kwargs: object,
    ) -> torch.Tensor:
        assert context is module.mega_moe_context
        assert dispatch_rows <= mega_capacity
        assert value.shape[0] == dispatch_rows
        calls.append(value)
        assert_route(value, weights, indices)
        expected_mask = [i < ep.active_rows for i in range(dispatch_rows)]
        assert kwargs["x_active_mask"].tolist() == expected_mask
        return value * (0.25 + 0.75 * 4)

    monkeypatch.setattr(kernels, "mega_moe", mega_experts, raising=False)

    def fused_experts(
        value: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        s1: torch.Tensor,
        s2: torch.Tensor,
        mask: torch.Tensor,
        group: str,
        max_output_size: int,
        limit: float,
    ) -> torch.Tensor:
        calls.append(value)
        assert value.shape[0] == dispatch_rows
        assert_route(value, weights, indices)
        assert mask.tolist() == [i < ep.active_rows for i in range(dispatch_rows)]
        assert group == "ep-test"
        # Workspace is bounded by real routing assignments, not the
        # padded shape submitted by every EP peer. All ranks use one cap.
        expected_receive_rows = {(7, 3): 24, (7, 0): 16, (0, 7): 16, (1, 1): 8}
        assert max_output_size == expected_receive_rows[raw]
        assert 2 * sum(raw) <= max_output_size <= dispatch_rows * 2 * cfg.ep_size
        assert limit == cfg.swiglu_limit
        return value * (0.25 + 0.75 * 4)

    monkeypatch.setattr(kernels, "dispatch_ffn_combine", fused_experts, raising=False)
    monkeypatch.setattr(distributed, "moe_ep_comm_name", lambda device: "ep-test", raising=False)
    expected = hidden * 2 * (0.25 + 0.75 * 4 + 0.125)
    expected[raw[cfg.dp_rank] :] = 0
    # Restore the other TP owner's independently computed source rows.
    padded = torch.zeros(layout.padded_rows, 3)
    padded[:rows] = expected

    def gather(local: torch.Tensor, dim: int, tp_size: int) -> torch.Tensor:
        assert dim == 0 and tp_size == cfg.tp_size
        torch.testing.assert_close(local, sp_shard(expected, layout), rtol=0, atol=0)
        return padded

    monkeypatch.setattr(distributed, "tp_all_gather", gather, raising=False)

    class _Norm(nn.Module):
        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return value * 2

    with forward_context(context):
        output = module._forward_eplv2(source if fc1 else hidden, _Norm(), layout if fc1 else None)
    assert len(calls) == 1
    torch.testing.assert_close(output, sp_shard(expected, layout) if fc1 else expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [0, 1, 5, 2051])
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("rank", range(2))
@pytest.mark.parametrize("fused", [False, True])
def test_cp_expert_dispatch_returns_only_owned_rows(
    rows: int, native: bool, rank: int, fused: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllm.python.models import deepseek_v41 as v41

    cfg = replace(_config(rank), tp_size=1, tp_rank=0, cp_size=2, cp_rank=rank)
    _validate_eplv2(cfg, "ascend")
    full = torch.arange(rows * 3, dtype=torch.float32).reshape(rows, 3)
    hidden = full[rank::2] if native else full
    module = _moe(cfg)
    module._eplv2_ffn_combine_enabled = fused
    monkeypatch.setattr(v41, "get_current_prefill_cp_runtime", lambda: object() if native else None)
    monkeypatch.setattr(module, "_w8a8_bias_topk", lambda h, norm: (h, h[:, :1], h[:, :1].int()))
    monkeypatch.setattr(module, "_run_gated_shared_experts", lambda h: h)

    width = max(1, (rows + 1) // 2)
    expected = hidden if native else full[rank * width : (rank + 1) * width]

    def dispatch(h: torch.Tensor, *args: object, x_active_mask: torch.Tensor, **kwargs: object) -> torch.Tensor:
        torch.testing.assert_close(h[x_active_mask], expected)
        return h * 2

    monkeypatch.setattr(kernels, "ep_moe_quantized_alltoall", dispatch, raising=False)
    monkeypatch.setattr(distributed, "moe_ep_group", lambda device: object(), raising=False)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda value, **kwargs: value.fill_(width))
    fused_rows = []

    def ffn(value: torch.Tensor, *args: object) -> torch.Tensor:
        assert 0 < len(value) <= 1024
        fused_rows.append(len(value))
        return value * 2

    monkeypatch.setattr(kernels, "dispatch_ffn_combine", ffn, raising=False)
    monkeypatch.setattr(distributed, "moe_ep_comm_name", lambda device: "ep-test", raising=False)

    def gather(value: torch.Tensor, dim: int, size: int, group: str) -> torch.Tensor:
        assert not native and (dim, size, group) == (0, 2, "cp")
        assert len(value) == width
        torch.testing.assert_close(value[: len(expected)], expected * 3)
        assert not value[len(expected) :].count_nonzero()
        return full * 3

    monkeypatch.setattr(distributed, "all_gather", gather, raising=False)
    with forward_context(_context((rows, 0), (0, 1))):
        torch.testing.assert_close(module._forward_cp_experts(hidden, None), hidden * 3)
    if fused:
        assert sum(fused_rows) == width
        return

    # An EP peer owns more tokens, including a final tile with no local work.
    module.w4a8_dynamic = module._eplv2_mega_moe_enabled = True
    module._mega_moe_num_max_tokens_per_rank = 512
    module.experts_w13_scale_bias = torch.ones(1)
    module.experts_w2_scale_bias = torch.full((1,), 2.0)
    reduce = MagicMock(side_effect=lambda value, **kwargs: value.fill_(1538))
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    tiles = []

    def mega(context: torch.Tensor, h: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        assert args[4] is module.mega_moe_w13_scale and args[5] is module.mega_moe_w2_scale
        assert args[9] == 512
        assert kwargs["w13_scale_bias"] is module.experts_w13_scale_bias
        assert kwargs["w2_scale_bias"] is module.experts_w2_scale_bias
        assert kwargs["swiglu_limit"] == cfg.swiglu_limit
        mask = kwargs["x_active_mask"]
        assert len(h) == len(args[0]) == len(args[1]) == len(mask)
        assert not h[~mask].count_nonzero()
        tiles.append((len(h), int(mask.sum())))
        return (h * 2).masked_fill(~mask[:, None], float("nan"))

    monkeypatch.setattr(kernels, "mega_moe", mega, raising=False)
    next_layer = copy(module)
    next_layer.layer_id = 1
    with forward_context(_context((rows, 0), (0, 1))):
        for layer in (module, next_layer):
            torch.testing.assert_close(layer._forward_cp_experts(hidden, None), hidden * 3)
    reduce.assert_called_once()
    assert reduce.call_args.kwargs["op"] == torch.distributed.ReduceOp.MAX
    assert (
        tiles
        == [
            (512, len(expected[:512])),
            (512, len(expected[512:1024])),
            (512, len(expected[1024:])),
            (2, 0),
        ]
        * 2
    )
