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
"""Attention wiring for the DSV4.1 python_v2 route.

The kernels need a MUSA device, so these cases check the contract instead: the
module must call registered ops with the arity those ops declare.
"""

from __future__ import annotations

import inspect
import sys
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

from xllm.python_v2.platforms.musa.models import deepseek_v41 as model
from xllm.python_v2.platforms.musa.models import deepseek_v41_attention as attention
from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops
from xllm.python_v2.platforms.musa.ops.distributed import communication
from xllm.python_v2.platforms.musa.ops.mate import deepseek_v41 as mate_ops

_BASE = {
    "hidden_size": 256,
    "n_layers": 2,
    "n_heads": 4,
    "head_dim": 64,
    "vocab_size": 1024,
    "q_lora_rank": 64,
    "kv_lora_rank": 64,
}


def _op_arity(name: str) -> int:
    return len(inspect.signature(getattr(ops, name)).parameters)


def test_output_rotation_quantizes_after_inverse_only_for_prefill(monkeypatch: pytest.MonkeyPatch) -> None:
    value = torch.zeros(73, 64, 512, dtype=torch.bfloat16)
    positions = torch.arange(73)
    table = torch.ones(73, 64)

    def fused(tensor: torch.Tensor, pos: torch.Tensor, rope: torch.Tensor, inverse: bool) -> torch.Tensor:
        assert inverse and tensor is value and pos is positions and rope is table
        return tensor + 2

    monkeypatch.setattr(ops, "deepseek_v41_rope_table_qdq", fused)
    monkeypatch.setattr(ops, "deepseek_v41_rope_table", lambda x, *_: x + 1)
    monkeypatch.setattr(ops, "deepseek_v41_block32_qdq", lambda x: (x * 3,))
    rotate = attention._rotation_qdq
    torch.testing.assert_close(rotate(value, positions, table, inverse=True), value + 2)
    torch.testing.assert_close(rotate(value, positions, table, inverse=False), value + 3)
    torch.testing.assert_close(rotate(value, positions, table, inverse=True, skip=True), value + 1)
    torch.testing.assert_close(rotate(value[:48], positions[:48], table, inverse=True), value[:48] + 3)
    # The wide grouped projection uses transposed output instead of the vec8 path.
    value = torch.zeros(513, 64, 512, dtype=torch.bfloat16)
    positions = torch.arange(513)
    table = torch.ones(513, 64)
    torch.testing.assert_close(rotate(value, positions, table, inverse=True), value + 3)


def test_query_tail_uses_inplace_result_only_for_supported_prefill(monkeypatch: pytest.MonkeyPatch) -> None:
    query = torch.empty(49, 64, 512, dtype=torch.bfloat16)
    positions = torch.arange(49)
    table = torch.empty(49, 64)
    fallback = torch.empty(0)

    def rotate(value: torch.Tensor, pos: torch.Tensor, rope: torch.Tensor) -> None:
        assert value is query and pos is positions and rope is table
        value[0, 0, -1] = 23

    monkeypatch.setattr(ops, "deepseek_v41_query_tail_inplace", rotate)
    monkeypatch.setattr(ops, "deepseek_v41_rope_table", lambda *args: fallback)
    assert attention._rotate_query(query, positions, table, True) is query
    assert query[0, 0, -1].item() == 23
    assert attention._rotate_query(query[:48], positions[:48], table, True) is fallback
    assert attention._rotate_query(query[:, :8], positions, table, True) is fallback
    assert attention._rotate_query(query, positions, table, False) is fallback


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("deepseek_v41_rope_table", 4),
        ("deepseek_v41_mate_sparse_attention", 6),
        ("deepseek_v41_indexer_score", 7),
        ("deepseek_v41_indexer_select", 5),
        ("deepseek_v41_mhc_prenorm_native", 8),
        ("deepseek_v41_mhc_prenorm_meta", 8),
        ("deepseek_v41_mhc_bf16_rms_meta", 7),
    ],
)
def test_referenced_ops_are_declared(name: str, expected: int) -> None:
    assert _op_arity(name) == expected


def test_full_prefill_window_consumes_carried_mix_before_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    layer = model.DeepseekV41DecoderLayer.__new__(model.DeepseekV41DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.layer_id = 21
    layer._tail_norm = True
    layer._fast_prefill_post = True
    layer._wmma_max_rows = 0
    layer.input_norm = model.RMSNorm(16, 1e-5)
    layer.ffn_norm = model.RMSNorm(16, 1e-6)
    state = SimpleNamespace(shard=None, is_spec_verify=False, query_lengths=(128,))
    hidden = torch.ones(128, 4, 16, dtype=torch.bfloat16)
    carry, pre, post = torch.ones(3, 128, 4).unbind()
    comb = torch.eye(4).expand(128, -1, -1)
    for part in ("attn", "ffn"):
        for attr in ("fn", "scale", "base", "bf16"):
            setattr(layer, f"hc_{part}_{attr}", None)
    layer._hc_metadata = lambda *args, **kwargs: (pre, post, comb)
    calls = []

    def pre_norm(tensor: torch.Tensor, mix: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        assert tensor is hidden and mix is carry and weight is layer.input_norm.weight and eps == 1e-5
        calls.append("pre")
        return tensor[:, 0] * 3

    def post_norm(
        tensor: torch.Tensor, residual: torch.Tensor, post_arg: torch.Tensor, matrix: torch.Tensor,
        mix: torch.Tensor, weight: torch.Tensor, eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert tensor.eq(3).all() and residual is hidden and post_arg is post and matrix is comb
        assert mix is pre and weight is layer.ffn_norm.weight and eps == 1e-6
        calls.append("mid")
        return residual * 2, tensor * 2

    def ffn_residual(
        value: torch.Tensor, residual: torch.Tensor, post_arg: torch.Tensor, matrix: torch.Tensor
    ) -> torch.Tensor:
        assert value.eq(6).all() and residual.eq(2).all() and post_arg is post and matrix is comb
        calls.append("ffn")
        return residual + value.unsqueeze(1)

    monkeypatch.setattr(ops, "deepseek_v41_mhc_post_fast", ffn_residual)
    monkeypatch.setattr(torch.ops.xllm_ops, "deepseek_v41_mhc_pre_norm", pre_norm, raising=False)
    monkeypatch.setattr(torch.ops.xllm_ops, "deepseek_v41_mhc_post_norm", post_norm, raising=False)
    layer.attention = lambda x, *args, **kwargs: x
    windows = []

    def moe(value: torch.Tensor, *args: object, full_prefill_window: bool = False, **kwargs: object) -> torch.Tensor:
        windows.append(full_prefill_window)
        return value

    layer.moe = moe
    ids = torch.arange(128)
    result, carried = layer(hidden, carry, ids, ids, hidden, state, -1)
    assert calls == ["pre", "mid", "ffn"] and carried is pre and result.eq(8).all()
    state.query_lengths = (64, 64)
    layer(hidden, carry, ids, ids, hidden, state, -1)
    assert calls == ["pre", "mid", "ffn", "pre", "mid", "ffn"]
    state.query_lengths = (128, 1)
    layer(hidden, carry, ids, ids, hidden, state, -1)
    state.query_lengths = (128,)
    state.is_spec_verify = True
    layer(hidden, carry, ids, ids, hidden, state, -1)
    assert calls == ["pre", "mid", "ffn", "pre", "mid", "ffn"]
    assert windows == [True, True, False, False]


def test_small_prefill_post_uses_local_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    layer = model.DeepseekV41DecoderLayer.__new__(model.DeepseekV41DecoderLayer)
    layer._fast_prefill_post = True
    layer._tail_fast_mhc_max_rows = 1024
    residual = torch.zeros(129, 4, 256, dtype=torch.bfloat16)
    post = torch.zeros(129, 4)
    comb = torch.zeros(129, 4, 4)
    result = torch.empty_like(residual[:128])
    monkeypatch.setattr(ops, "deepseek_v41_mhc_post_fast", lambda *args: result)
    assert layer._post(residual[:128, 0], residual[:128], post[:128], comb[:128], True) is result
    assert layer._post(residual[:, 0], residual, post, comb, True).size(0) == 129
    assert layer._post(residual[:128, 0], residual[:128], post[:128], comb[:128], False) is not result


@pytest.mark.parametrize(("rows", "partitioned"), [(73, True), (128, False), (256, False)])
def test_prefill_mhc_uses_resident_rows(monkeypatch: pytest.MonkeyPatch, rows: int, partitioned: bool) -> None:
    layer = model.DeepseekV41DecoderLayer.__new__(model.DeepseekV41DecoderLayer)
    layer.cfg = model.DeepseekV41Config.from_dict({**_BASE, "window_size": 128})
    layer._tail_meta = not partitioned
    layer._tail_fast_mhc_max_rows = 1024 if rows > 128 else 128
    layer._mhc_directory = "assets"
    residual = torch.ones((rows, 4, 256), dtype=torch.bfloat16)
    weight = torch.zeros((24, 1024))
    scale, base = torch.ones(3), torch.zeros(24)

    def metadata(flat: torch.Tensor, fn: torch.Tensor, *args: object) -> tuple[torch.Tensor, ...]:
        assert flat.shape == (rows, 1024) and flat.dtype == torch.bfloat16
        assert fn is weight and args[2] == "assets"
        return flat, scale, base

    monkeypatch.setattr(ops, "deepseek_v41_mhc_prenorm_meta", metadata)
    result = layer._hc_metadata(
        residual, weight, scale, base, weight.bfloat16() if partitioned else None, partitioned=partitioned
    )
    assert result[1] is scale and result[2] is base
    if not partitioned:
        verify = layer._hc_metadata(residual, weight, scale, base, is_spec_verify=True)
        assert verify[1].shape == (rows, 4)


def test_prefill_indexer_routes_prepared_visibility_to_mate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XLLM_DSV41_INDEXER_AOT_DIR", "/indexer")
    monkeypatch.setattr(torch.ops.xllm_ops, "deepseek_v41_indexer_score", lambda *args: args, raising=False)
    monkeypatch.setattr(ops, "indexer_score", lambda *args: args)
    positions = torch.arange(65)
    visible = ((positions + 1) // 2).int()
    keys = torch.empty(32, 128, dtype=torch.bfloat16)
    query = torch.empty(65, 32, 128, dtype=torch.bfloat16)
    weights = torch.empty(65, 32, dtype=torch.bfloat16)
    args = ops.deepseek_v41_indexer_score(query, keys, weights, positions, 32, 2, visible)
    assert args[4:7] == (32, 2, "/indexer")
    assert args[7] is visible
    short = ops.deepseek_v41_indexer_score(query[:6], keys, weights[:6], positions[:6], 32, 2, visible[:6])
    assert len(short) == 7
    inputs = (query[:4], keys, weights[:4], positions[:4], 32, 2, visible[:4])
    monkeypatch.setattr(ops, "indexer_score", lambda *args, **options: options.get("fp32_accum", False))
    assert ops.deepseek_v41_verify_score(*inputs)
    assert not ops.deepseek_v41_indexer_score(*inputs)


def test_indexer_warmup_covers_prefill_and_verify(monkeypatch: pytest.MonkeyPatch) -> None:
    scorer = import_module("xllm.python_v2.platforms.musa.ops.triton.deepseek_v41.indexer_score")
    modes: list[bool] = []

    def compile_kernel(kernel: object, grid: object, args: object, *, FP32_ACCUM: bool = False) -> None:
        assert kernel is scorer.indexer_score_kernel
        modes.append(FP32_ACCUM)

    monkeypatch.setattr(scorer, "compile_without_launch", compile_kernel)
    scorer.indexer_score_warmup()
    assert modes == [False, True]


def test_triton_warmup_primes_launcher_without_running_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    common = import_module("xllm.python_v2.platforms.musa.ops.triton.deepseek_v41.common")
    calls: list[str] = []

    class Compiled:
        @property
        def run(self) -> object:
            calls.append("load launcher")
            return None

    def compile_kernel(*args: object, **options: object) -> Compiled:
        assert args == (7,) and options == {"grid": (1, 1, 1)}
        calls.append("compile")
        return Compiled()

    monkeypatch.setenv("TRITON_CACHE_DIR", "/unused-test-cache")
    common.compile_without_launch(SimpleNamespace(warmup=compile_kernel), (1, 1, 1), (7,))
    assert calls == ["compile", "load launcher"]


def test_grouped_layers_are_marked_by_compress_ratio() -> None:
    cfg = model.DeepseekV41Config.from_dict({**_BASE, "compress_ratios": [0, 2]})
    cfg.validate()
    assert cfg.compress_ratio(0) == 0
    assert cfg.compress_ratio(1) == 2


def test_attention_needs_visibility_lengths() -> None:
    """Missing visibility lengths must fail before any device work starts."""
    cfg = model.DeepseekV41Config.from_dict(_BASE)
    module = model.DeepseekV41Attention.__new__(model.DeepseekV41Attention)
    module.cfg = cfg
    module.layer_id = 0
    module.compress_ratio = 0
    with pytest.raises(ValueError, match="visibility lengths"):
        model.DeepseekV41Attention.forward(
            module,
            hidden=None,
            positions=None,
            rope_table=None,
            score_table=None,
            visible=None,
        )


def test_decode_moe_arity_matches_the_registered_op() -> None:
    assert _op_arity("deepseek_v41_gate_topk") == 8


def test_masked_w4a8_passes_mate_jit_artifact_to_fp8_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    values = torch.empty(2, 128, 256, dtype=torch.float8_e4m3fn)
    scales = torch.empty(2, 128, 1)
    weight = torch.empty(2, 256, 128, dtype=torch.int8)
    weight_scales = torch.empty(2, 256, 2, dtype=torch.bfloat16)
    counts = torch.tensor([2, 3], dtype=torch.int32)

    def gemm(
        lhs: torch.Tensor, lhs_scale: torch.Tensor, rhs: torch.Tensor, rhs_scale: torch.Tensor,
        counts_arg: torch.Tensor, artifact: str, per_token: bool,
    ) -> torch.Tensor:
        assert lhs is values and lhs_scale is scales and rhs is weight and rhs_scale is weight_scales
        assert counts_arg is counts and artifact == "/jit/masked.so" and per_token
        return torch.full((2, 128, 256), 2, dtype=torch.bfloat16)

    monkeypatch.setattr(mate_ops, "warmup_w4a8_masked_gemm", lambda: "/jit/masked.so")
    monkeypatch.setattr(torch.ops.xllm_ops, "deepseek_v41_w4a8_masked_gemm", gemm, raising=False)
    output = ops.deepseek_v41_w4a8_masked_gemm(values, scales, weight, weight_scales, counts)
    torch.testing.assert_close(output, torch.full_like(output, 2))


@pytest.mark.parametrize("rows", [12, 513])
def test_mt_experts_load_local_shard_and_route_prefill(monkeypatch: pytest.MonkeyPatch, rows: int) -> None:
    cfg = model.DeepseekV41Config.from_dict(
        {
            **_BASE,
            "n_heads": 8,
            "tp_size": 8,
            "ep_size": 8,
            "ep_rank": 3,
            "n_routed_experts": 16,
            "moe_intermediate_size": 256,
        }
    )
    monkeypatch.setenv("XLLM_DSV41_PREFILL_RAGGED_S4FP8_DIR", "ragged")
    moe = model.DeepseekV41MoE(cfg, 0, torch.bfloat16, torch.device("cpu"), strided_experts=True)
    prefix = "layers.0.ffn."
    experts = torch.arange(16, dtype=torch.float32)
    checkpoint = {prefix + "gate.weight": experts[:, None].expand(16, 256).clone(), prefix + "gate.bias": experts}
    for expert_id in (3, 11):
        for projection in ("w1", "w3", "w2"):
            key = f"{prefix}experts.{expert_id}.{projection}"
            checkpoint[f"{key}.weight"] = torch.full((256, 128), -expert_id, dtype=torch.int8)
            checkpoint[f"{key}.weight_scale_inv"] = torch.full((256, 2), 0.375)
            checkpoint[f"{key}.input_scale"] = torch.tensor(
                expert_id + (1 if projection == "w2" else 0), dtype=torch.bfloat16
            )
    for projection in ("w1", "w3", "w2"):
        key = f"{prefix}shared_experts.{projection}"
        checkpoint[f"{key}.weight"] = torch.zeros((256, 256), dtype=torch.uint8)
        checkpoint[f"{key}.scale"] = torch.full((8, 8), 128, dtype=torch.uint8)
    _, missing = moe.load_weights([checkpoint])
    assert not missing
    assert moe.first_expert == 6
    assert moe.expert_gate_up[:, 0, 0].tolist() == [-3, -11]
    assert moe.expert_gate_up_scale.dtype == torch.bfloat16
    assert moe.expert_gate_up_scale[:, 0, 0].tolist() == [0.375, 0.375]
    assert moe.gate_bias[6:8].tolist() == [3.0, 11.0]
    assert moe.gate_bias_vl is None
    assert moe.shared_w1_scale[0, 0].item() == 2.0

    # Exercise automatic MUSA layout conversion through the real loader.
    monkeypatch.delenv("XLLM_WAVE9P_GU_SWIGLU_CAP32_SO", raising=False)
    for expert_id in (3, 11):
        checkpoint[f"{prefix}experts.{expert_id}.w3.weight"].fill_(expert_id)
    shared_max_rows = moe._shared_max_rows
    moe.device = SimpleNamespace(type="musa")
    moe._shared_max_rows = 0
    moe._w9z_decode_ragged = False
    monkeypatch.setattr(ops, "deepseek_v41_w4a8_prewarm_const_scale", lambda *_args: None)
    _, missing = moe.load_weights([checkpoint])
    assert not missing and moe._w9p_blk8
    assert moe.expert_gate_up[0, :16, 0].tolist() == [-3] * 8 + [3] * 8
    moe.device = torch.device("cpu")
    moe._shared_max_rows = shared_max_rows
    _, missing = moe.load_weights([checkpoint])
    assert not missing

    # Only the device operators are substituted. Python still drives routing,
    # chooses the prefill kernel, reduces the EP contributions and adds shared.
    weights = torch.ones(rows, 1, dtype=torch.float32)
    expert_ids = torch.full((rows, 1), 6, dtype=torch.long)
    route_rows = torch.arange(rows, dtype=torch.int32)[:, None]
    counts = torch.ones(2, dtype=torch.int32)
    monkeypatch.setattr(ops, "deepseek_v4_gate_bf16_fp32", lambda *args: torch.zeros(rows, 16))
    monkeypatch.setattr(ops, "deepseek_v41_gate_topk", lambda *args: (weights, expert_ids))
    monkeypatch.setattr(moe, "_shared_expert", lambda hidden: torch.full_like(hidden, 2))
    reduced: list[torch.Tensor] = []

    def native_reduce(output: torch.Tensor) -> torch.Tensor:
        reduced.append(output)
        return output.mul_(3)

    monkeypatch.setitem(sys.modules, "xllm_runtime", SimpleNamespace(moe_ep_all_reduce=native_reduce))

    def dispatch(
        hidden: torch.Tensor, ids: torch.Tensor, first: int, local: int, static_scale: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert hidden.shape == (12, 256)
        assert ids is expert_ids and (first, local, static_scale) == (6, 2, 11.0)
        return hidden, weights, counts, route_rows

    def ragged(hidden: torch.Tensor, ids: torch.Tensor, routes: torch.Tensor, *args: object) -> torch.Tensor:
        assert hidden.shape == (513, 256)
        assert ids is expert_ids and routes is weights
        assert args[4:7] == (6, 11.0, 12.0)
        return torch.ones_like(hidden, dtype=torch.float32)

    monkeypatch.setattr(ops, "deepseek_v41_w4a8_dispatch", dispatch)
    monkeypatch.setattr(ops, "deepseek_v41_w4a8_masked_gemm", lambda dispatched, *args: dispatched)
    monkeypatch.setattr(ops, "deepseek_v41_w4a8_swiglu_quant", lambda packed, *args: (packed, weights))
    monkeypatch.setattr(ops, "deepseek_v41_w4a8_combine", lambda down, *args: torch.ones_like(down).float())
    monkeypatch.setattr(ops, "deepseek_v41_prefill_ragged_experts", ragged)
    hidden = torch.zeros(rows, 256, dtype=torch.bfloat16)
    result = moe(hidden, torch.arange(rows, dtype=torch.long))
    torch.testing.assert_close(result, torch.full_like(hidden, 5))
    assert len(reduced) == 1
    torch.testing.assert_close(reduced[0], torch.full_like(reduced[0], 3))


def test_verify_shared_shard_is_reduced_once_with_local_experts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XLLM_DSV41_PREFILL_RAGGED_S4FP8_DIR", raising=False)
    cfg = model.DeepseekV41Config.from_dict(
        {
            **_BASE,
            "n_heads": 8,
            "tp_size": 8,
            "ep_size": 8,
            "ep_rank": 3,
            "n_routed_experts": 16,
            "moe_intermediate_size": 256,
        }
    )
    moe = model.DeepseekV41MoE(cfg, 0, torch.bfloat16, torch.device("cpu"), eager_shared_bf16=True)
    moe._shared_max_rows = 6
    moe._gate_up_input_scale = moe._down_input_scale = 1.0
    series = torch.arange(256, dtype=torch.bfloat16)
    moe.shared_w1.copy_(series[:, None])
    moe.shared_w3.copy_(-series[:, None])
    moe.shared_w2.copy_(series[None, :])
    moe._prepare_shared_tp8()
    hidden = torch.zeros(6, 256, dtype=torch.bfloat16)
    ids = torch.arange(6)

    def shared(value: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, limit: float) -> torch.Tensor:
        assert w13.is_contiguous() and w2.is_contiguous()
        local = series[96:128]
        torch.testing.assert_close(w13[:, 0], torch.cat((local, -local)))
        torch.testing.assert_close(w2[0], local)
        return torch.full_like(value, 2)

    monkeypatch.setattr(moe, "_route", lambda *args: (None, None))
    # 1.011 rounds to 1.0078125. Its sum with 2 is exactly a BF16 tie.
    def padded(value: torch.Tensor, *args: object, output_bf16: bool = False) -> torch.Tensor:
        dtype = torch.bfloat16 if output_bf16 else torch.float32
        return torch.full_like(value, 1.011, dtype=dtype)

    monkeypatch.setattr(moe, "_forward_padded", padded)
    monkeypatch.setattr(moe, "_shared_expert", lambda value: torch.full_like(value, 2))
    monkeypatch.setattr(ops, "deepseek_v41_shared_wmma", shared)
    monkeypatch.setattr(communication, "moe_ep_all_reduce", lambda value: value.mul_(3))
    torch.testing.assert_close(moe(hidden, ids), torch.full_like(hidden, 5.03125), rtol=0, atol=0)
    torch.testing.assert_close(moe(hidden, ids, is_spec_verify=True), torch.full_like(hidden, 9), rtol=0, atol=0)
    tail = hidden.new_zeros((128, hidden.size(1)))
    tail_ids = torch.arange(128)
    torch.testing.assert_close(moe(tail, tail_ids, full_prefill_window=True), torch.full_like(tail, 5.03125))
    moe._shared_max_rows = 128
    torch.testing.assert_close(moe(tail, tail_ids, full_prefill_window=True), torch.full_like(tail, 9))
    torch.testing.assert_close(moe(tail, tail_ids), torch.full_like(tail, 5.03125))


@pytest.mark.parametrize("embedded", [False, True])
def test_moe_ep_reduce_without_active_native_context(monkeypatch: pytest.MonkeyPatch, embedded: bool) -> None:
    if embedded:
        monkeypatch.setitem(sys.modules, "xllm_runtime", SimpleNamespace(moe_ep_all_reduce=lambda _value: None))
    else:
        monkeypatch.delitem(sys.modules, "xllm_runtime", raising=False)
    monkeypatch.setattr(communication, "_GROUPS", {})
    value = torch.ones(2)
    ep_group = object()
    calls: list[object] = []

    def all_reduce(tensor: torch.Tensor, *, group: object) -> None:
        assert tensor is value and group is ep_group
        calls.append(group)
        tensor.mul_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    for name in ("tp", "dp"):
        communication.register_group(name, object(), device=value.device)
    with pytest.raises(RuntimeError, match="MUSA moe_ep group on cpu must be explicitly initialized"):
        communication.moe_ep_all_reduce(value)
    assert not calls

    communication.register_group("moe_ep", ep_group, device=value.device)
    assert communication.moe_ep_all_reduce(value) is None
    assert calls == [ep_group]
    torch.testing.assert_close(value, torch.full_like(value, 2))


def test_dense_layer_is_rejected() -> None:
    """Every DSV4.1 layer is sparse; a dense layer config must not build."""
    cfg = model.DeepseekV41Config.from_dict(
        {**_BASE, "first_k_dense_replace": 1, "n_layers": 2, "compress_ratios": [0, 0]}
    )
    cfg.validate()
    layer = model.DeepseekV41DecoderLayer.__new__(model.DeepseekV41DecoderLayer)
    with pytest.raises(NotImplementedError, match="dense"):
        model.DeepseekV41DecoderLayer.__init__(layer, cfg, 0, dtype=None, device=None, library_path="/tmp")


def test_layer_selection_covers_the_stack() -> None:
    cfg = model.DeepseekV41Config.from_dict({**_BASE, "n_layers": 6})
    assert [layer_id for layer_id in range(cfg.n_layers) if cfg.is_moe_layer(layer_id)] == [0, 1, 2, 3, 4, 5]


def test_model_is_registered_for_the_python_v2_route() -> None:
    from xllm.python_v2.platforms.musa.registrations import MUSA_REGISTRATIONS

    registered = {model_type for entry in MUSA_REGISTRATIONS for model_type in entry.model_types}
    assert "deepseek_v41" in registered
    assert "DeepseekV41ForCausalLM" in registered


def test_target_embeds_image_rows_and_preserves_unmasked_text() -> None:
    target = model.DeepseekV41ForCausalLM(
        {
            **_BASE,
            "device": "cpu",
            "n_layers": 1,
            "n_routed_experts": 2,
            "n_activated_experts": 1,
            "moe_intermediate_size": 64,
            "o_groups": 2,
            "o_lora_rank": 32,
            "max_position_embeddings": 32,
        }
    )
    target.model.layers = torch.nn.ModuleList()
    target.model.norm = torch.nn.Identity()
    tokens = torch.tensor([3, 4, 5])
    mask = torch.tensor([False, True, False])
    image = torch.ones(1, target.cfg.hidden_size, dtype=torch.bfloat16)
    with torch.no_grad():
        weight = target.model.embed_tokens.weight
        weight.copy_(torch.arange(weight.numel(), dtype=torch.int32).remainder_(251).reshape_as(weight))
    baseline = target.model.embed_tokens(tokens)
    prepared = target.prepare_multimodal_inputs(tokens, {"image|embedding": image, "image|mask": mask})
    actual = target(tokens, torch.arange(tokens.numel()), prepared.inputs_embeds)
    torch.testing.assert_close(actual[mask], image)
    torch.testing.assert_close(actual[~mask], baseline[~mask])


def test_p02_w9p_blk8_interleave_and_fused_gu_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify W9P blk8 weight/scale interleaving and fused GU+SwiGLU dispatch + fallback."""
    moe = model.DeepseekV41MoE.__new__(model.DeepseekV41MoE)
    torch.nn.Module.__init__(moe)
    moe.experts_per_rank = 2
    moe.first_expert = 0
    moe.swiglu_limit = 7.0
    moe._gate_up_input_scale = 0.25
    moe._down_input_scale = 0.5
    # 2 experts, 2 * I = 32 (I = 16, nb = 2), K/2 = 4, scale K = 2
    raw_w = torch.arange(2 * 32 * 4, dtype=torch.int8).reshape(2, 32, 4)
    raw_s = torch.arange(2 * 32 * 2, dtype=torch.bfloat16).reshape(2, 32, 2)
    moe.register_buffer("expert_gate_up", raw_w.clone())
    moe.register_buffer("expert_gate_up_scale", raw_s.clone())
    moe.register_buffer("expert_down", torch.zeros(2, 8, 2, dtype=torch.int8))
    moe.register_buffer("expert_down_scale", torch.zeros(2, 8, 1, dtype=torch.bfloat16))
    prewarmed: list[float] = []
    monkeypatch.setattr(ops, "deepseek_v41_w4a8_prewarm_const_scale", lambda _t, s: prewarmed.append(s))
    moe._interleave_gate_up_blk8_inplace()
    assert moe._w9p_blk8 is True
    assert prewarmed == [0.5]
    # Block 0 gate = rows 0..7 -> 0..7; block 0 up = rows 16..23 -> 8..15; block 1 gate = 8..15 -> 16..23
    torch.testing.assert_close(moe.expert_gate_up[:, 0:8], raw_w[:, 0:8])
    torch.testing.assert_close(moe.expert_gate_up[:, 8:16], raw_w[:, 16:24])
    torch.testing.assert_close(moe.expert_gate_up[:, 16:24], raw_w[:, 8:16])
    torch.testing.assert_close(moe.expert_gate_up_scale[:, 8:16], raw_s[:, 16:24])

    hidden = torch.zeros(4, 8, dtype=torch.bfloat16)
    eids = torch.zeros(4, 2, dtype=torch.int64)
    disp = torch.zeros(2, 32, 8, dtype=torch.float8_e4m3fn)
    dscale = torch.ones(2, 32, 1, dtype=torch.float32)
    counts = torch.tensor([2, 2], dtype=torch.int32)
    rrows = torch.zeros(4, 2, dtype=torch.int32)
    calls: list[str] = []
    monkeypatch.setattr(ops, "deepseek_v41_w4a8_dispatch", lambda *a: (disp, dscale, counts, rrows))
    act = torch.zeros(2, 32, 16, dtype=torch.float8_e4m3fn)
    ascale = torch.full((2, 32, 1), 0.5, dtype=torch.float32)
    allow_fused = [True]

    def fake_fused(*_a: object) -> tuple[torch.Tensor, torch.Tensor] | None:
        calls.append("fused")
        return (act, ascale) if allow_fused[0] else None

    monkeypatch.setattr(ops, "deepseek_v41_w4a8_masked_gemm_swiglu_fp8", fake_fused)
    monkeypatch.setattr(
        ops,
        "deepseek_v41_w4a8_masked_gemm",
        lambda x, *_a: (calls.append(f"gemm:{x.shape[-1]}"), torch.zeros(2, 32, 8, dtype=torch.bfloat16))[1],
    )
    monkeypatch.setattr(
        ops,
        "deepseek_v41_w4a8_swiglu_quant",
        lambda *_a: (calls.append("swiglu"), (act, ascale))[1],
    )
    down, rr = moe._forward_padded_raw(hidden, eids)
    assert rr is rrows and down.shape == (2, 32, 8)
    assert calls == ["fused", "gemm:16"]

    calls.clear()
    allow_fused[0] = False
    moe._forward_padded_raw(hidden, eids)
    assert calls == ["fused", "gemm:8", "swiglu", "gemm:16"]


def test_p02_fused_ar_mhc_and_cross_layer_norm_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fused Attention AR+mHC+ffn_norm, fused MoE AR+mHC+next_norm, and _ep_ipc accounting."""
    from xllm.python_v2.platforms.musa import deepseek_v41_verify_replay as replay

    layer = model.DeepseekV41DecoderLayer.__new__(model.DeepseekV41DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.cfg = model.DeepseekV41Config.from_dict({**_BASE, "device": "cpu", "hidden_size": 16})
    layer.layer_id = 0
    layer._tail_norm = False
    layer._fast_prefill_post = False
    layer._wmma_max_rows = 0
    layer._use_fused_ar_mhc = True
    layer._fused_ar_max_m = 128
    layer._cross_layer_norm = True
    layer.input_norm = model.RMSNorm(16, 1e-5)
    layer.ffn_norm = model.RMSNorm(16, 1e-6)
    for part in ("attn", "ffn"):
        for attr in ("fn", "scale", "base", "bf16", "wmma"):
            setattr(layer, f"hc_{part}_{attr}", None)
    hidden = torch.ones(6, 4, 16, dtype=torch.bfloat16)
    carry, pre, post = torch.ones(3, 6, 4).unbind()
    comb = torch.eye(4).expand(6, -1, -1)
    layer._hc_metadata = lambda *a, **kw: (pre, post, comb)
    state = SimpleNamespace(shard=None, is_spec_verify=True, query_lengths=(6,))
    attn_skip: list[bool] = []

    class _FakeAttn:
        def can_skip_tp8_allreduce(self, _st: object, rows: int) -> bool:
            return rows <= 128

        def __call__(
            self, tensor: torch.Tensor, *_args: object, skip_tp8_allreduce: bool = False, **_kwargs: object
        ) -> torch.Tensor:
            attn_skip.append(skip_tp8_allreduce)
            return tensor + 1

    layer.attention = _FakeAttn()
    fused_calls: list[str] = []

    def fake_attn_fused(
        partial: torch.Tensor,
        _add: object,
        res: torch.Tensor,
        _hp: torch.Tensor,
        _hc: torch.Tensor,
        _hpre: torch.Tensor | None,
        nw: torch.Tensor | None,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fused_calls.append(f"attn:{eps}:{nw is layer.ffn_norm.weight}")
        return res * 2, partial * 3

    def fake_moe_fused(
        _eo: torch.Tensor,
        _ei: torch.Tensor,
        _rr: torch.Tensor,
        _rw: torch.Tensor,
        _fe: int,
        addend: torch.Tensor | None,
        res: torch.Tensor,
        _hp: torch.Tensor,
        _hc: torch.Tensor,
        hpre: torch.Tensor | None,
        nw: torch.Tensor | None,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert addend is not None
        fused_calls.append(f"moe:{eps}:{hpre is pre}:{nw is not None}")
        return res + 1, (torch.full((6, 16), 7.0, dtype=torch.bfloat16) if nw is not None else None)

    monkeypatch.setitem(
        sys.modules,
        "xllm_runtime",
        SimpleNamespace(
            dsv41_allreduce_mhc_post_norm=fake_attn_fused,
            dsv41_w4a8_combine_ar_mhc=fake_moe_fused,
            dsv41_w4a8_combine_ar_mhc_max_rows=lambda _hidden: 128,
        ),
    )
    moe = model.DeepseekV41MoE.__new__(model.DeepseekV41MoE)
    torch.nn.Module.__init__(moe)
    moe.first_expert = 0
    moe.swiglu_limit = 7.0
    moe._fused_w4a8_ar_mhc = True
    moe._fused_w4a8_ar_max_m = 128
    moe._shared_max_rows = 96
    moe._shared_overlap = False
    moe._gate_up_input_scale = 0.25
    moe._down_input_scale = 0.5
    moe._shared_w13_local = torch.zeros(4, 16, dtype=torch.bfloat16)
    moe._shared_w2_local = torch.zeros(16, 2, dtype=torch.bfloat16)
    moe._route = lambda h, *_a: (torch.ones(h.size(0), 2), torch.zeros(h.size(0), 2, dtype=torch.int64))
    moe._forward_padded_raw = lambda h, _e: (torch.zeros(2, 32, 16, dtype=torch.bfloat16), torch.zeros(h.size(0), 2, dtype=torch.int32))
    monkeypatch.setattr(ops, "deepseek_v41_shared_wmma", lambda h, *_a: torch.ones_like(h))
    layer.moe = moe

    precomputed = torch.full((6, 16), 2.0, dtype=torch.bfloat16)
    next_w = torch.ones(16, dtype=torch.bfloat16)
    ids = torch.arange(6)
    with replay._ep_ipc(1):
        next_h, next_pre, next_norm = layer._forward_layer(
            hidden, carry, ids, ids, hidden, state, -1,
            precomputed_input_norm=precomputed, next_norm_spec=(next_w, 1e-4),
        )
    assert attn_skip == [True]
    assert fused_calls == ["attn:1e-06:True", "moe:0.0001:True:True"]
    assert next_pre is pre
    assert next_norm is not None and torch.equal(next_norm, torch.full((6, 16), 7.0, dtype=torch.bfloat16))
    torch.testing.assert_close(next_h, torch.full_like(hidden, 3.0))


def test_p02_cross_layer_norm_respects_engram_boundary() -> None:
    """Verify DeepseekV41Model disables cross-layer norm before Engram layers and fuses final norm."""
    target_model = model.DeepseekV41Model.__new__(model.DeepseekV41Model)
    torch.nn.Module.__init__(target_model)
    target_model.cfg = model.DeepseekV41Config.from_dict({
        **_BASE, "device": "cpu", "hidden_size": 16, "n_layers": 3, "engram_layer_ids": [1],
    })
    target_model._partition_end = -1
    target_model._pending_verify = None
    target_model._pending_tree = None
    target_model.embed_tokens = torch.nn.Embedding(32, 16, dtype=torch.bfloat16)
    target_model.norm = model.RMSNorm(16, 1e-5)
    target_model.engram = SimpleNamespace(prepare=lambda *_a: object(), inject=lambda _idx, h, _step: h + 1)
    seen_specs: list[tuple[int, bool, bool]] = []

    class _StubLayer(torch.nn.Module):
        def __init__(self, idx: int) -> None:
            super().__init__()
            self.idx = idx
            self.input_norm = model.RMSNorm(16, 1e-5)
            self.attention = SimpleNamespace(compress_ratio=0)

        def _forward_layer(
            self,
            hidden: torch.Tensor,
            carried_pre: torch.Tensor,
            *_a: object,
            precomputed_input_norm: torch.Tensor | None = None,
            next_norm_spec: tuple[torch.Tensor, float] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            seen_specs.append((self.idx, precomputed_input_norm is not None, next_norm_spec is not None))
            out_norm = (
                torch.full((hidden.size(0), hidden.size(2)), float(self.idx + 10), dtype=torch.bfloat16)
                if next_norm_spec is not None
                else None
            )
            return hidden, carried_pre, out_norm

    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
        DeepseekV41AttentionStep,
    )

    target_model.layers = torch.nn.ModuleList([_StubLayer(0), _StubLayer(1), _StubLayer(2)])
    state = DeepseekV41AttentionStep(
        caches=(),
        swa_table=torch.zeros(1, 1, dtype=torch.int32),
        compressed_tables={},
        query_lengths=(6,),
        context_lengths=(6,),
        is_spec_verify=True,
    )

    ids = torch.arange(6)
    rope = (torch.zeros(6, 2), torch.zeros(6, 2))
    with set_forward_context(ForwardContext({DeepseekV41AttentionStep: state})):
        out = target_model(ids, ids, rope, None, -1)
    # Layer 0 -> before Engram layer 1: next_norm_spec must be None
    # Layer 1 -> before layer 2: next_norm_spec present, passed to layer 2
    # Layer 2 -> final self.norm: next_norm_spec present, returned directly as model output
    assert seen_specs == [(0, False, False), (1, False, True), (2, True, True)]
    torch.testing.assert_close(out, torch.full((6, 16), 12.0, dtype=torch.bfloat16))


def test_p02_tree_verify_forwards_skip_tp8_allreduce(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tree-verify fast path must forward skip_tp8_allreduce to _project_output."""
    import xllm.python_v2.platforms.musa.models.deepseek_v41_attention as attn_mod

    attn = attn_mod.DeepseekV41Attention.__new__(attn_mod.DeepseekV41Attention)
    torch.nn.Module.__init__(attn)
    attn.cfg = model.DeepseekV41Config.from_dict({**_BASE, "device": "cpu", "hidden_size": 16})
    attn.layer_id = 0
    attn.compress_ratio = 0
    attn.owns_indexer = False
    attn._use_query_tail = False
    attn._skip_verify_qdq = True
    attn._verify_output_weight = torch.ones(16, 4, dtype=torch.bfloat16)
    attn._verify_library = "fake.so"
    attn.q_lora_proj = lambda x: x
    attn.kv_proj = lambda x: x
    attn._normalize_qkv = lambda q, k, *_a, **_kw: (q, k)
    attn._prepare_queries = lambda q, **_kw: (q, q)
    attn._use_tp8_projection = lambda _state, _rows: True
    attn._attend_packed_tree = lambda q, *_a: q

    captured_flags: list[bool] = []

    def _fake_project_output(
        result: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        shard: object = None,
        *,
        skip_qdq: bool = False,
        skip_tp8_allreduce: bool = False,
    ) -> torch.Tensor:
        del positions, rope_table, shard, skip_qdq
        captured_flags.append(skip_tp8_allreduce)
        return result

    attn._project_output = _fake_project_output
    monkeypatch.setattr(attn_mod, "_activation_qdq", lambda x, **_kw: x)
    monkeypatch.setattr(attn_mod, "_rotate_query", lambda q, *_a: q)

    fake_device = SimpleNamespace(type="musa")
    fake_hidden = SimpleNamespace(device=fake_device, size=lambda d=None: 6 if d == 0 else (6, 16))
    fake_cache = SimpleNamespace(swa=torch.zeros(1, 16, 16, dtype=torch.bfloat16))
    fake_tree = SimpleNamespace(batches=(object(),), requests=(object(),), packed=None)
    state = SimpleNamespace(
        query_lengths=(6,),
        context_lengths=(16,),
        shard=None,
        is_spec_verify=True,
        caches=(fake_cache,),
        tree=fake_tree,
    )
    positions = torch.arange(6, dtype=torch.int64)
    rope_table = torch.zeros(16, 2)

    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context

    with set_forward_context(ForwardContext({})):
        out = attn.forward(fake_hidden, positions, rope_table, state=state, skip_tp8_allreduce=True)
    assert out is fake_hidden
    assert captured_flags == [True]


def test_dsv41_parallel_embedding_shards_hidden_and_gathers(monkeypatch: pytest.MonkeyPatch) -> None:
    full_weight = torch.arange(12 * 16, dtype=torch.bfloat16).view(12, 16)
    emb = model._Dsv41ParallelEmbedding(12, 16, tp_size=4, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert emb.weight.shape == (12, 4)
    emb.weight.data.copy_(full_weight.narrow(1, 4, 4))

    def _fake_tp_all_gather(value: torch.Tensor, *, dim: int, world_size: int) -> torch.Tensor:
        assert dim == -1 and world_size == 4
        ids_rows = value.size(0)
        assert value.shape == (ids_rows, 4)
        slices = [torch.nn.functional.embedding(tokens, full_weight.narrow(1, r * 4, 4)) for r in range(4)]
        torch.testing.assert_close(value, slices[1])
        return torch.cat(slices, dim=-1)

    monkeypatch.setattr(model.distributed, "tp_all_gather", _fake_tp_all_gather)
    tokens = torch.tensor([0, 3, 11], dtype=torch.int64)
    out = emb(tokens)
    torch.testing.assert_close(out, torch.nn.functional.embedding(tokens, full_weight))


def test_mk_late_l39_last1_and_cache_only_early_exit() -> None:
    """Verify final-layer last-row slicing and cfg.enable_swa_bounded_replay wiring."""
    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
        DeepseekV41AttentionStep,
    )

    called_layers: list[int] = []

    class _RecordingLayer(torch.nn.Module):
        def __init__(self, idx: int) -> None:
            super().__init__()
            self.idx = idx
            self.input_norm = model.RMSNorm(16, 1e-5)
            self.attention = SimpleNamespace(compress_ratio=0)
            self.seen_last_row_only: bool | None = None

        def _forward_layer(
            self,
            hidden: torch.Tensor,
            carried_pre: torch.Tensor,
            *_a: object,
            precomputed_input_norm: torch.Tensor | None = None,
            next_norm_spec: tuple[torch.Tensor, float] | None = None,
            last_row_only: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            del precomputed_input_norm, next_norm_spec
            called_layers.append(self.idx)
            self.seen_last_row_only = last_row_only
            out_h = hidden + float(self.idx + 1)
            if last_row_only and out_h.size(0) > 1:
                return out_h[-1:].contiguous(), carried_pre[-1:].contiguous(), None
            return out_h, carried_pre, None

    def _build_model(*, enable_replay: bool, last1: bool) -> tuple[model.DeepseekV41Model, list[_RecordingLayer]]:
        m = model.DeepseekV41Model(
            model.DeepseekV41Config.from_dict(
                {
                    **_BASE,
                    "device": "cpu",
                    "hidden_size": 16,
                    "n_layers": 2,
                    "window_size": 4,
                    "kv_source_layer_ids": [0],
                    "layers_to_capture": [1],
                    "enable_swa_bounded_replay": enable_replay,
                }
            ),
            torch.bfloat16,
            torch.device("cpu"),
            "",
        )
        m._mk_late_l39_last1, m._mk_late_cross_layer_norm = last1, False
        m.engram = None
        torch.manual_seed(0)
        m.embed_tokens.weight.data.normal_()
        layers = [_RecordingLayer(0), _RecordingLayer(1)]
        m.layers = torch.nn.ModuleList(layers)
        return m, layers

    ids = torch.arange(4)
    rope = (torch.zeros(4, 2), torch.zeros(4, 2))
    state = DeepseekV41AttentionStep(
        caches=(),
        swa_table=torch.zeros(1, 1, dtype=torch.int32),
        compressed_tables={},
        query_lengths=(4,),
        context_lengths=(4,),
        is_spec_verify=False,
    )
    m_ref, ref_layers = _build_model(enable_replay=False, last1=False)
    m_opt, opt_layers = _build_model(enable_replay=False, last1=True)
    assert m_ref._replay_layer == -1
    assert m_opt._replay_layer == -1
    with set_forward_context(ForwardContext({DeepseekV41AttentionStep: state})):
        ref_out, ref_aux = m_ref(ids, ids, rope, None, -1)
        got_out, got_aux = m_opt(ids, ids, rope, None, -1)
    assert [layer.seen_last_row_only for layer in ref_layers] == [False, False]
    assert [layer.seen_last_row_only for layer in opt_layers] == [False, True]
    assert got_out.shape == ref_out.shape == (4, 16)
    assert got_aux.shape == ref_aux.shape == (4, 16)
    torch.testing.assert_close(got_out[-1], ref_out[-1])
    torch.testing.assert_close(got_aux, ref_aux)
    assert torch.count_nonzero(got_out[:-1]) == 0

    called_layers.clear()
    m_early, _ = _build_model(enable_replay=True, last1=False)
    assert m_early._replay_layer == 1
    early_state = DeepseekV41AttentionStep(
        caches=(),
        swa_table=torch.zeros(1, 1, dtype=torch.int32),
        compressed_tables={},
        query_lengths=(4,),
        context_lengths=(4,),
        is_spec_verify=False,
        cache_only_prefill=True,
    )
    with set_forward_context(ForwardContext({DeepseekV41AttentionStep: early_state})):
        early_out, early_aux = m_early(ids, ids, rope, None, -1)
    assert called_layers == [0]
    assert early_out.shape == (0, 16)
    assert early_aux.shape == (0, 16)


def test_late_cross_layer_mhc_post_norm_preserves_output(monkeypatch: pytest.MonkeyPatch) -> None:
    layer = model.DeepseekV41DecoderLayer.__new__(model.DeepseekV41DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.layer_id = 21
    layer._tail_norm = True
    layer._tail_fast_mhc_max_rows = 1024
    layer._fast_prefill_post = True
    layer._wmma_max_rows = 0
    layer._mhc_meta_overlap = False
    layer._use_fused_ar_mhc = False
    layer.input_norm = model.RMSNorm(16, 1e-5)
    layer.ffn_norm = model.RMSNorm(16, 1e-6)
    next_w = torch.full((16,), 2.0, dtype=torch.bfloat16)
    state = SimpleNamespace(shard=None, is_spec_verify=False, query_lengths=(128,))
    hidden = torch.ones(128, 4, 16, dtype=torch.bfloat16)
    carry, pre, post = torch.ones(3, 128, 4).unbind()
    comb = torch.eye(4).expand(128, -1, -1)
    for part in ("attn", "ffn"):
        for attr in ("fn", "scale", "base", "bf16"):
            setattr(layer, f"hc_{part}_{attr}", None)
    layer._hc_metadata = lambda *args, **kwargs: (pre, post, comb)
    layer.attention = lambda x, *args, **kwargs: x
    layer.moe = lambda value, *args, **kwargs: value
    calls: list[tuple[str, float]] = []

    def _fake_post_norm(
        x: torch.Tensor, res: torch.Tensor, _p: torch.Tensor, _m: torch.Tensor, _mix: torch.Tensor, w: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(("post_norm", eps))
        return res + 1, x + w.unsqueeze(0)

    monkeypatch.setattr(ops, "deepseek_v41_mhc_pre_norm", lambda x, *_: x[:, 0] * 3)
    monkeypatch.setattr(ops, "deepseek_v41_mhc_post_norm", _fake_post_norm)
    monkeypatch.setattr(ops, "deepseek_v41_mhc_post_fast", lambda _v, res, *_args: res + 5)
    ids = torch.arange(128)
    nxt_h, nxt_pre, nxt_norm = layer._forward_layer(
        hidden, carry, ids, ids, hidden, state, -1, next_norm_spec=(next_w, 1e-7)
    )
    assert [c[1] for c in calls] == [1e-6, 1e-7]
    assert nxt_pre is pre and nxt_h.eq(3).all() and nxt_norm is not None and nxt_norm.eq(6).all()
    calls.clear()
    nxt_h2, _nxt_pre2, nxt_norm2 = layer._forward_layer(
        hidden, carry, ids, ids, hidden, state, -1, next_norm_spec=(next_w, 1e-7), last_row_only=True
    )
    assert [c[1] for c in calls] == [1e-6]
    assert nxt_norm2 is None and nxt_h2.shape == (1, 4, 16)


def test_sqmma_max_m_and_moe_prepad_compat(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.models import deepseek_v41_attention as attn_mod
    from xllm.python_v2.platforms.musa.models import deepseek_v41_moe as moe_mod

    assert attn_mod._default_sqmma_max_m(torch.device("cpu")) == 48
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda _d: SimpleNamespace(multi_processor_count=60),
        ),
        raising=False,
    )
    assert attn_mod._default_sqmma_max_m(SimpleNamespace(type="musa")) == 60
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda _d: SimpleNamespace(multi_processor_count=56),
        ),
        raising=False,
    )
    assert attn_mod._default_sqmma_max_m(SimpleNamespace(type="musa")) == 56

    cfg = SimpleNamespace(tp_rank=0, tp_size=8)
    moe = object.__new__(moe_mod.DeepseekV41MoE)
    moe.cfg = cfg
    moe._prefill_shared_rs_overlap = False
    moe._shared_expert = lambda x: torch.zeros_like(x)
    seen_shapes: list[tuple[int, ...]] = []

    def _fake_rs(out: torch.Tensor, inp: torch.Tensor, group: object = None) -> None:
        seen_shapes.append(tuple(inp.shape))
        out.copy_(inp[: out.size(0)])

    monkeypatch.setattr(torch.distributed, "reduce_scatter_tensor", _fake_rs)
    monkeypatch.setattr(moe_mod.distributed, "tp_group", lambda _d: object())
    monkeypatch.setattr(
        moe_mod.distributed,
        "tp_all_gather",
        lambda v, *, dim=0, world_size=8: v.repeat(world_size, 1),
    )
    hidden = torch.zeros((10, 4))
    prepadded = torch.arange(24 * 4, dtype=torch.float32).reshape(24, 4)
    out = moe_mod.DeepseekV41MoE._reduce_prefill(moe, prepadded, hidden, None)
    assert seen_shapes == [(16, 4)]
    assert out.shape == (10, 4)
    assert torch.equal(out[:2], prepadded[:2])

    moe_cfg = model.DeepseekV41Config.from_dict(
        {
            **_BASE,
            "n_heads": 8,
            "tp_size": 8,
            "ep_size": 8,
            "ep_rank": 0,
            "n_routed_experts": 16,
            "moe_intermediate_size": 256,
        }
    )
    inst = moe_mod.DeepseekV41MoE(moe_cfg, 0, torch.bfloat16, torch.device("cpu"))
    assert inst._ragged_min_rows == 128


def test_l3_multi_request_l39_l4a_ipc_ag_and_l6_vit_batching(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
        DeepseekV41AttentionStep,
    )
    from xllm.python_v2.platforms.musa.models import deepseek_v41_moe as moe_mod
    from xllm.python_v2.platforms.musa.models import deepseek_v41_vision as vis_mod

    class _Layer(torch.nn.Module):
        def __init__(self, idx: int) -> None:
            super().__init__()
            self.idx = idx
            self.input_norm = model.RMSNorm(8, 1e-5)
            self.attention = SimpleNamespace(compress_ratio=0)
            self.seen_selected: list[int] | None = None

        def _forward_layer(
            self,
            hidden: torch.Tensor,
            carried_pre: torch.Tensor,
            *_a: object,
            precomputed_input_norm: torch.Tensor | None = None,
            next_norm_spec: tuple[torch.Tensor, float] | None = None,
            last_row_only: bool = False,
            selected_rows: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            self.seen_selected = None if selected_rows is None else selected_rows.tolist()
            out_h = hidden + float(self.idx + 1)
            if selected_rows is not None:
                return (
                    out_h.index_select(0, selected_rows).contiguous(),
                    carried_pre.index_select(0, selected_rows).contiguous(),
                    None,
                )
            return out_h, carried_pre, None

    q_lens = (3, 1, 5)
    ids = torch.arange(sum(q_lens), dtype=torch.int64)
    pos = torch.arange(sum(q_lens), dtype=torch.int64)
    m = model.DeepseekV41Model.__new__(model.DeepseekV41Model)
    torch.nn.Module.__init__(m)
    m.cfg = SimpleNamespace(
        hidden_size=8,
        hc_mult=2,
        engram_layer_ids=(),
        layers_to_capture=(),
        window_size=16,
        kv_source_layer_ids=(),
    )
    m.embed_tokens = torch.nn.Embedding(16, 8)
    m.layers = torch.nn.ModuleList([_Layer(0), _Layer(1)])
    m.norm = model.RMSNorm(8, 1e-5)
    m.engram = None
    m._partition_end = -1
    m._replay_layer = -1
    m._mk_late_l39_last1 = True
    m._mk_late_cross_layer_norm = False
    m._zerocopy_prefill_tail = False
    step = DeepseekV41AttentionStep(
        caches=(),
        swa_table=torch.zeros((3, 1), dtype=torch.int64),
        compressed_tables={},
        query_lengths=q_lens,
        context_lengths=q_lens,
    )
    with set_forward_context(ForwardContext({DeepseekV41AttentionStep: step})):
        out = m(ids, pos, (torch.ones((4, 2)), torch.ones((4, 2))), None, 0)
    assert m.layers[0].seen_selected is None
    assert m.layers[1].seen_selected == [2, 3, 8]
    assert out.shape == (9, 8)
    assert torch.count_nonzero(out[[0, 1, 4, 5, 6, 7]]) == 0

    packed = torch.arange(32, dtype=torch.uint8).reshape(2, 16)
    calls: dict[str, object] = {}

    def _fake_ipc(t: torch.Tensor, *, world_size: int, max_bytes: int) -> torch.Tensor | None:
        calls["ipc"] = (world_size, max_bytes)
        return None if calls.get("fb") else t.unsqueeze(0).expand(world_size, -1, -1).contiguous()

    def _fake_ag(dst: torch.Tensor, src: torch.Tensor, *, group: object) -> None:
        calls["mccl"] = group
        dst.copy_(src.unsqueeze(0).expand(2, -1, -1).reshape_as(dst))

    monkeypatch.setattr(moe_mod.distributed, "try_ipc_allgather", _fake_ipc)
    monkeypatch.setattr(moe_mod.distributed, "tp_group", lambda _d: "pg")
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", _fake_ag)
    out_ipc = moe_mod._allgather_packed_fp8_gate(packed, world_size=2, total_rows=3)
    assert calls["ipc"] == (2, 4 * 1024 * 1024) and "mccl" not in calls
    calls["fb"] = True
    out_fb = moe_mod._allgather_packed_fp8_gate(packed, world_size=2, total_rows=3)
    assert calls["mccl"] == "pg" and torch.equal(out_ipc, out_fb)

    vis = vis_mod.DeepseekV41Vision.__new__(vis_mod.DeepseekV41Vision)
    torch.nn.Module.__init__(vis)
    vis.image_start = torch.nn.Parameter(torch.zeros((1,), dtype=torch.bfloat16))
    monkeypatch.setattr(vis_mod, "_select_image_patches", lambda p, s, e, _a, _b: p[s:e])
    monkeypatch.setattr(vis_mod, "_to_device_patches", lambda p, _d, _dt: p)
    batched_calls: list[int] = []
    vis.vision = lambda _p, g: (batched_calls.append(len(g)) or torch.zeros((len(g) * 4, 2)))
    vis.aligner = lambda chunks, _g: list(chunks)
    vis._parameters.pop("image_start", None)
    vis.__dict__["image_start"] = SimpleNamespace(device=SimpleNamespace(type="musa"), dtype=torch.bfloat16)
    vis._encode_and_align_1img = lambda *_a: (_ for _ in ()).throw(AssertionError("should batch >=2 imgs"))
    res = vis._encode_uniform_chunked(torch.zeros((2, 4, 2)), [(2, 2), (2, 2)], 4)
    assert batched_calls == [2] and len(res) == 2


def test_prefill_mhc_bf16_routing_killswitch_and_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _hc_metadata BF16 prefill routing, 128/129 & 1024/1025 boundaries,
    kill-switch rollback, 16B alignment guard, autocast safety, and weight binding.
    """
    from contextlib import nullcontext

    cfg_tp8 = model.DeepseekV41Config.from_dict({**_BASE, "tp_size": 8, "ep_size": 8, "hc_mult": 4, "window_size": 128})

    class _MusaProxy:
        def __init__(self, tensor: torch.Tensor, *, ptr: int = 256) -> None:
            self._t, self._ptr = tensor, ptr
            self.device = SimpleNamespace(type="musa")
            self.dtype, self.ndim, self.shape = tensor.dtype, tensor.ndim, tensor.shape

        def size(self, dim: int | None = None) -> torch.Size | int:
            return self._t.size() if dim is None else self._t.size(dim)

        def flatten(self, start_dim: int = 0) -> "_MusaProxy":
            return _MusaProxy(self._t.flatten(start_dim), ptr=self._ptr)

        def contiguous(self) -> "_MusaProxy":
            return self

        def clone(self) -> "_MusaProxy":
            return _MusaProxy(self._t.clone(), ptr=256)

        def data_ptr(self) -> int:
            return self._ptr

        def float(self) -> torch.Tensor:
            return self._t.float()

    def _make_layer(*, early: bool, opt_on: bool, mhc_dir: str = "assets") -> model.DeepseekV41DecoderLayer:
        layer = model.DeepseekV41DecoderLayer.__new__(model.DeepseekV41DecoderLayer)
        layer.layer_id, layer.cfg = (0 if early else 21), cfg_tp8
        layer._bf16_prefill, layer._tail_meta, layer._mhc_bf16_prefill_opt = early, (not early), opt_on
        layer._tail_fast_mhc_max_rows, layer._wmma_max_rows, layer._wmma_splits = 1024, 256, 16
        layer._mhc_directory = mhc_dir
        return layer

    events: list[str] = []
    width = 32
    _orig_linear, _orig_autocast = torch.nn.functional.linear, torch.amp.autocast
    linear_mode = ["bf16"]
    linear_calls = [0]

    def _fake_linear(inp: object, weight: object) -> object:
        t_in = inp._t if isinstance(inp, _MusaProxy) else inp
        t_w = weight._t if isinstance(weight, _MusaProxy) else weight
        out = _orig_linear(t_in, t_w)
        if not isinstance(inp, _MusaProxy):
            return out
        linear_calls[0] += 1
        if linear_mode[0] == "fp16" or (linear_mode[0] == "fp16_once" and linear_calls[0] == 1):
            return _MusaProxy(out.to(torch.float16), ptr=256)
        return _MusaProxy(out, ptr=256)

    def _rec(tag: str, flat: object, scale: object, base: object) -> tuple[object, object, object]:
        if tag == "bf16":
            assert flat.data_ptr() % 16 == 0
        events.append(f"{tag}:{flat.size(0)}")
        return flat, scale, base

    monkeypatch.setattr(
        torch.amp, "autocast",
        lambda device_type, **kw: nullcontext() if (device_type == "musa" and not hasattr(torch, "musa")) else _orig_autocast(device_type=device_type, **kw),
    )
    monkeypatch.setattr(ops, "deepseek_v41_mhc_bf16_rms_meta", lambda f, r, s, b, *_a: (assert_bf16_raw(f, r) or _rec("bf16", f, s, b)))
    monkeypatch.setattr(ops, "deepseek_v41_mhc_prenorm_meta", lambda f, _w, s, b, *_a: _rec("prenorm", f, s, b))
    monkeypatch.setattr(ops, "deepseek_v41_mhc_prenorm_native", lambda f, _w, s, b, *_a: _rec("wmma", f, s, b))
    monkeypatch.setattr(ops, "deepseek_v4_hc_pre_metadata", lambda m, *_a: _rec("fp32", m, m, m))
    monkeypatch.setattr(torch.nn.functional, "linear", _fake_linear)

    def assert_bf16_raw(flat: object, raw: object) -> None:
        assert raw.shape == (flat.size(0), 24) and raw.dtype == torch.bfloat16

    w_fp32 = torch.zeros((24, width), dtype=torch.float32)
    w_wmma_raw = torch.nn.functional.pad(w_fp32.bfloat16(), (0, 0, 0, 8)).contiguous()
    w_bf16_slice = w_wmma_raw[:24]
    assert w_bf16_slice.data_ptr() == w_wmma_raw.data_ptr()
    w_bf16, w_wmma = _MusaProxy(w_bf16_slice), _MusaProxy(w_wmma_raw)
    scale, base = _MusaProxy(torch.ones(3, dtype=torch.float32)), _MusaProxy(torch.zeros(24, dtype=torch.float32))

    def _run(rows: int, *, early: bool, opt_on: bool, mhc_dir: str = "assets", ptr: int = 256,
             part: bool = False, verify: bool = False, wmma: object = None) -> list[str]:
        events.clear()
        res = _MusaProxy(torch.ones((rows, 4, width // 4), dtype=torch.bfloat16), ptr=ptr)
        _make_layer(early=early, opt_on=opt_on, mhc_dir=mhc_dir)._hc_metadata(
            res, w_fp32, scale, base, w_bf16, partitioned=part, is_spec_verify=verify, wmma_weight=wmma
        )
        return list(events)

    # 1. Early/tail large unpartitioned prefill + kill-switch=0 exact rollback (zero tail bypass)
    for rows in (2126, 4088, 4089, 8192):
        assert _run(rows, early=True, opt_on=True) == [f"bf16:{rows}"]
        assert _run(rows, early=False, opt_on=True) == [f"bf16:{rows}"]
        assert _run(rows, early=True, opt_on=False) == ([f"bf16:{rows}"] if rows >= 4089 else [f"fp32:{rows}"])
        assert _run(rows, early=False, opt_on=False) == [f"fp32:{rows}"]

    # 2. Priority order & boundaries: WMMA > resident (early <=128, tail <=1024, partitioned <512) > BF16
    assert _run(128, early=False, opt_on=True, verify=True, wmma=w_wmma) == ["wmma:128"]
    assert _run(128, early=True, opt_on=True) == ["prenorm:128"]
    assert _run(128, early=True, opt_on=False) == ["prenorm:128"]
    assert _run(129, early=True, opt_on=True) == ["bf16:129"]
    assert _run(129, early=True, opt_on=False) == ["fp32:129"]
    assert _run(1024, early=False, opt_on=True) == ["prenorm:1024"]
    assert _run(1025, early=False, opt_on=True) == ["bf16:1025"]
    assert _run(256, early=True, opt_on=True, part=True) == ["prenorm:256"]
    assert _run(2126, early=False, opt_on=True, verify=True) == ["fp32:2126"]

    # 3. Unset XLLM_DSV41_MATE_MHC_DIR must NOT expand BF16 into <=128 early, <=1024 tail, or short partitioned
    assert _run(64, early=True, opt_on=True, mhc_dir="") == ["fp32:64"]
    assert _run(128, early=True, opt_on=True, mhc_dir="") == ["fp32:128"]
    assert _run(129, early=True, opt_on=True, mhc_dir="") == ["bf16:129"]
    assert _run(512, early=False, opt_on=True, mhc_dir="") == ["fp32:512"]
    assert _run(1024, early=False, opt_on=True, mhc_dir="") == ["fp32:1024"]
    assert _run(256, early=True, opt_on=True, mhc_dir="", part=True) == ["fp32:256"]

    # 4. Alignment, CPU rejection, FP16 autocast rejection, no double-retry, FP32 fallback precision
    assert _run(2126, early=False, opt_on=True, ptr=258) == ["fp32:2126"]
    assert _run(4089, early=True, opt_on=False, ptr=258) == ["bf16:4089"]
    events.clear()
    cpu_out = _make_layer(early=True, opt_on=False)._hc_metadata(
        torch.ones((4089, 4, width // 4), dtype=torch.bfloat16), w_fp32, torch.ones(3), torch.zeros(24), w_bf16_slice
    )
    assert events == [] and cpu_out[0].shape == (4089, 4)
    linear_mode[0] = "fp16"
    assert _run(4089, early=True, opt_on=False) == ["fp32:4089"]
    assert _run(2126, early=False, opt_on=True) == ["fp32:2126"]
    linear_mode[0], linear_calls[0] = "fp16_once", 0
    assert _run(4089, early=True, opt_on=True) == ["fp32:4089"] and linear_calls[0] == 1
    monkeypatch.setattr(torch.nn.functional, "linear", _orig_linear)
    with torch.amp.autocast(device_type="cpu", dtype=torch.float16, enabled=True):
        ac = _make_layer(early=False, opt_on=True, mhc_dir="")._hc_metadata(
            torch.full((4, 4, width // 4), 100.0, dtype=torch.bfloat16),
            torch.full((24, width), 100.0, dtype=torch.float32),
            torch.ones(3), torch.zeros(24), None,
        )
    assert all(torch.isfinite(t).all() for t in ac)

    # 5. Constructor invariants & zero-VRAM tail hc_*_bf16 weight binding
    monkeypatch.setattr(model, "DeepseekV41Attention", lambda *_a, **_kw: torch.nn.Identity())
    monkeypatch.setattr(model, "DeepseekV41MoE", lambda *_a, **_kw: torch.nn.Identity())
    cfg_ctor = model.DeepseekV41Config.from_dict({
        **_BASE, "hidden_size": 8, "tp_size": 8, "ep_size": 8, "hc_mult": 4, "window_size": 128, "first_k_dense_replace": 0,
    })
    for flag, exp in (("0", False), ("1", True)):
        monkeypatch.setenv("XLLM_DSV41_PYV2_MHC_BF16_PREFILL", flag)
        lay = model.DeepseekV41DecoderLayer(cfg_ctor, 21, torch.bfloat16, torch.device("cpu"), "")
        assert lay._tail_fast_mhc_max_rows == 1024 and lay._mhc_bf16_prefill_opt is exp

    for opt_on in (False, True):
        lay = _make_layer(early=False, opt_on=opt_on)
        torch.nn.Module.__init__(lay)
        lay.layer_id, lay.cfg, lay._bf16_prefill, lay._tail_meta = 21, cfg_tp8, False, True
        lay._mhc_bf16_prefill_opt, lay._wmma_max_rows = opt_on, 256
        lay.input_norm, lay.ffn_norm = model.RMSNorm(8, 1e-5), model.RMSNorm(8, 1e-5)
        lay.attention = lay.moe = SimpleNamespace(load_weights=lambda _sd: (0, []))
        sd = {"layers.21.attn_norm.weight": torch.ones(8), "layers.21.ffn_norm.weight": torch.ones(8)}
        for part in ("attn", "ffn"):
            lay.register_buffer(f"hc_{part}_wmma", None, persistent=False)
            lay.register_buffer(f"hc_{part}_bf16", None, persistent=False)
            lay.register_parameter(f"hc_{part}_fn", torch.nn.Parameter(torch.empty(24, width)))
            lay.register_parameter(f"hc_{part}_scale", torch.nn.Parameter(torch.empty(3)))
            lay.register_parameter(f"hc_{part}_base", torch.nn.Parameter(torch.empty(24)))
            sd[f"layers.21.hc_{part}_fn"] = torch.ones(24, width)
            sd[f"layers.21.hc_{part}_scale"] = torch.ones(3)
            sd[f"layers.21.hc_{part}_base"] = torch.zeros(24)
        missing: list[str] = []
        model.DeepseekV41ForCausalLM.__new__(model.DeepseekV41ForCausalLM)._load_attention([sd], 21, lay, missing)
        assert not missing
        for part in ("attn", "ffn"):
            wmma_b, bf16_b = getattr(lay, f"hc_{part}_wmma"), getattr(lay, f"hc_{part}_bf16")
            assert wmma_b is not None and wmma_b.shape == (32, width)
            assert (bf16_b is not None and bf16_b.shape == (24, width) and bf16_b.data_ptr() == wmma_b.data_ptr()) if opt_on else (bf16_b is None)
