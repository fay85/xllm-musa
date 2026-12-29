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

from typing import Optional

import pytest
import torch
from torch import nn

from xllm.python.layers.qlinear import QLinear, QLinearWeightLoader
from xllm.python.models import deepseek_v32
from xllm.python.models.glm5_next import Glm5NextForCausalLM


class _StateDict:
    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self._tensors = tensors

    def has(self, name: str) -> bool:
        return name in self._tensors

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._tensors[name]


@pytest.mark.parametrize("quant_format", ["static", "dynamic"])
@pytest.mark.parametrize("shard_dim", [None, 0, 1])
@pytest.mark.parametrize("rank", [0, 1])
def test_attention_quant_format_and_tp_shards(
    quant_format: str, shard_dim: Optional[int], rank: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # CPU tests provide the quantized-matmul layout without initializing NPU ops.
    monkeypatch.setattr(
        deepseek_v32.kernels, "prepare_quant_weight", lambda weight: weight.T.contiguous(), raising=False
    )
    weight = torch.arange(32, dtype=torch.int8).reshape(8, 4)
    scales = torch.arange(1, 9, dtype=torch.float32).reshape(8, 1)
    tensors = {"projection.weight": weight}
    if quant_format == "dynamic":
        tensors["projection.weight_scale"] = scales
    else:
        tensors.update(
            {
                "projection.deq_scale": scales.flatten(),
                "projection.quant_bias": torch.arange(8, dtype=torch.int32),
                "projection.input_scale": torch.ones(1),
                "projection.input_offset": torch.zeros(1),
            }
        )
    model = nn.Module()
    model.projection = QLinear(
        2 if shard_dim == 1 else 4,
        4 if shard_dim == 0 else 8,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        kind="static",
        row_parallel=shard_dim == 1,
    )
    loader = QLinearWeightLoader(model, [_StateDict(tensors)], 2, rank)
    Glm5NextForCausalLM._load_qlinear(model, loader, "", "projection", shard_dim)
    expected = weight if shard_dim is None else weight.chunk(2, dim=shard_dim)[rank]
    torch.testing.assert_close(model.projection._w8a8.weight, expected.transpose(0, 1).contiguous())
    assert model.projection.kind == quant_format
    assert model.projection.weight.numel() == 0
    if quant_format == "dynamic":
        expected_scales = scales.chunk(2, dim=0)[rank].flatten() if shard_dim == 0 else scales.flatten()
        torch.testing.assert_close(model.projection._w8a8.weight_scale, expected_scales)
        assert torch.count_nonzero(model.projection._w8a8.weight_offset) == 0
    else:
        expected_scales = scales.flatten()
        if shard_dim == 0:
            expected_scales = expected_scales.chunk(2)[rank]
        torch.testing.assert_close(model.projection._w8a8.deq_scale, expected_scales)


def test_dynamic_qlinear_prequantized_interfaces(monkeypatch: pytest.MonkeyPatch) -> None:
    def quant_matmul(
        x: torch.Tensor,
        weight: torch.Tensor,
        transpose: bool,
        weight_scale: torch.Tensor,
        _offset: object,
        pertoken: Optional[torch.Tensor],
        _bias: object,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        accumulated = x.int() @ (weight.t() if transpose else weight).int()
        if dtype == torch.int32:
            return accumulated
        return (accumulated.float() * weight_scale * pertoken[:, None]).to(dtype)

    monkeypatch.setattr(deepseek_v32.kernels, "quant_matmul", quant_matmul, raising=False)
    projection = QLinear(4, 2, device=torch.device("cpu"), dtype=torch.bfloat16, kind="dynamic")
    projection.resolve_quant(True)
    projection._w8a8.weight.data.copy_(torch.arange(8, dtype=torch.int8).reshape(2, 4))
    projection._w8a8.weight_scale.data = torch.tensor([0.5, 0.25])
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.int8)
    scales = torch.tensor([0.125])
    expected = x.int() @ projection._w8a8.weight.t().int()
    torch.testing.assert_close(projection.forward_accumulated(x), expected)
    torch.testing.assert_close(
        projection.forward_quantized(x, scales),
        (expected.float() * projection.weight_scale * scales[:, None]).bfloat16(),
    )


# ---------------------------------------------------------------------------
# Weight streaming (GLM-5.3-Flash LLM)
# ---------------------------------------------------------------------------


def _glm5_next_streaming_config(**overrides: object) -> dict[str, object]:
    cfg: dict[str, object] = {
        "hidden_size": 16,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "intermediate_size": 16,
        "moe_intermediate_size": 8,
        "vocab_size": 32,
        "q_lora_rank": 8,
        "kv_lora_rank": 8,
        "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 0,
        "v_head_dim": 4,
        "n_routed_experts": 2,
        "n_shared_experts": 1,
        "num_experts_per_tok": 1,
        "first_k_dense_replace": 1,
        "index_n_heads": 2,
        "index_head_dim": 4,
        "index_kpool": 2,
        "linear_attn_config": {"num_heads": 2, "head_dim": 4, "short_conv_kernel_size": 4, "full_attn_layers": [2, 3]},
        "indexer_types": ["full", "full", "full", "shared"],
        "dtype": "bfloat16",
        "device": "cpu",
    }
    cfg.update(overrides)
    return cfg


def _glm5_next_streaming_checkpoint(cfg: object) -> dict[str, torch.Tensor]:
    h, inter, moe_inter, ne = cfg.hidden_size, cfg.intermediate_size, cfg.moe_intermediate_size, cfg.n_routed_experts
    t: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(cfg.vocab_size, h),
        "model.norm.weight": torch.ones(h),
        "lm_head.weight": torch.randn(cfg.vocab_size, h),
    }

    def add_w8a8_dynamic(prefix: str, out: int, inp: int) -> None:
        t[prefix + ".weight"] = torch.randint(-8, 8, (out, inp), dtype=torch.int8)
        t[prefix + ".weight_scale"] = torch.rand(out, 1) + 0.1
        t[prefix + ".weight_offset"] = torch.zeros(out, 1)

    def add_w8a8_static(prefix: str, out: int, inp: int) -> None:
        t[prefix + ".weight"] = torch.randint(-8, 8, (out, inp), dtype=torch.int8)
        t[prefix + ".deq_scale"] = torch.rand(out) + 0.1
        t[prefix + ".quant_bias"] = torch.zeros(out, dtype=torch.int32)
        t[prefix + ".input_scale"] = torch.ones(1, dtype=torch.bfloat16)
        t[prefix + ".input_offset"] = torch.zeros(1, dtype=torch.bfloat16)

    for i in range(cfg.n_layers):
        p = f"model.layers.{i}."
        t[p + "input_layernorm.weight"] = torch.ones(h)
        t[p + "post_attention_layernorm.weight"] = torch.ones(h)
        for hc in ("attn_hc", "ffn_hc"):
            mix = (2 + cfg.hc_mult) * cfg.hc_mult
            t[p + f"{hc}.fn"] = torch.randn(mix, cfg.hc_mult * h)
            t[p + f"{hc}.base"] = torch.randn(mix)
            t[p + f"{hc}.scale"] = torch.randn(3)
        attn = p + "self_attn."
        if cfg.is_dsa(i):
            if i == 3:
                add_w8a8_dynamic(attn + "q_a_proj", cfg.q_lora_rank, h)
                add_w8a8_dynamic(attn + "kv_a_proj_with_mqa", cfg.kv_lora_rank, h)
                add_w8a8_dynamic(attn + "q_b_proj", cfg.n_heads * cfg.qk_nope_head_dim, cfg.q_lora_rank)
                add_w8a8_dynamic(attn + "o_proj", h, cfg.n_heads * cfg.v_head_dim)
            else:
                t[attn + "q_a_proj.weight"] = torch.randn(cfg.q_lora_rank, h)
                t[attn + "kv_a_proj_with_mqa.weight"] = torch.randn(cfg.kv_lora_rank, h)
                t[attn + "q_b_proj.weight"] = torch.randn(cfg.n_heads * cfg.qk_nope_head_dim, cfg.q_lora_rank)
                t[attn + "o_proj.weight"] = torch.randn(h, cfg.n_heads * cfg.v_head_dim)
            t[attn + "kv_b_proj.weight"] = torch.randn(
                cfg.n_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank
            )
            t[attn + "q_a_layernorm.weight"] = torch.ones(cfg.q_lora_rank)
            t[attn + "kv_a_layernorm.weight"] = torch.ones(cfg.kv_lora_rank)
            if not cfg.indexer_shared(i):
                idx = attn + "indexer."
                t[idx + "wq_b.weight"] = torch.randn(cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank)
                t[idx + "wk.weight"] = torch.randn(cfg.index_head_dim, h)
                t[idx + "weights_proj.weight"] = torch.randn(cfg.index_n_heads, h)
                t[idx + "index_kpool_compress_gate"] = torch.randn(cfg.index_head_dim, h)
                t[idx + "k_norm.weight"] = torch.ones(cfg.index_head_dim)
                t[idx + "k_norm.bias"] = torch.zeros(cfg.index_head_dim)
                t[idx + "index_kpool_compress_ape"] = torch.randn(cfg.index_kpool, cfg.index_head_dim)
        else:
            qkv = cfg.kda_num_heads * cfg.kda_head_dim
            for name, out in (
                ("q_proj", qkv),
                ("k_proj", qkv),
                ("v_proj", qkv),
                ("b_proj", cfg.kda_num_heads),
                ("f_a_proj", cfg.kda_head_dim),
                ("g_a_proj", cfg.kda_head_dim),
            ):
                t[attn + f"{name}.weight"] = torch.randn(out, h)
            t[attn + "g_b_proj.weight"] = torch.randn(qkv, cfg.kda_head_dim)
            t[attn + "conv1d.weight"] = torch.randn(3 * qkv, 1, cfg.short_conv_kernel_size)
            if i == 1:
                add_w8a8_static(attn + "o_proj", h, qkv)
            else:
                t[attn + "o_proj.weight"] = torch.randn(h, qkv)
            t[attn + "forget_gate.f_b_proj.weight"] = torch.randn(qkv, cfg.kda_head_dim)
            t[attn + "forget_gate.dt_bias"] = torch.randn(qkv)
            t[attn + "forget_gate.A_log"] = torch.randn(cfg.kda_num_heads)
            t[attn + "o_norm.weight"] = torch.ones(cfg.kda_head_dim)
        mlp = p + "mlp."
        if cfg.is_moe(i):
            t[mlp + "gate.weight"] = torch.randn(ne, h)
            t[mlp + "gate.e_score_correction_bias"] = torch.randn(ne)
            if i == 2:
                t[mlp + "experts.gate_up_proj"] = torch.randn(ne, 2 * moe_inter, h)
                t[mlp + "experts.down_proj"] = torch.randn(ne, h, moe_inter)
                t[mlp + "shared_experts.gate_proj.weight"] = torch.randn(moe_inter, h)
                t[mlp + "shared_experts.up_proj.weight"] = torch.randn(moe_inter, h)
                t[mlp + "shared_experts.down_proj.weight"] = torch.randn(h, moe_inter)
            else:
                for e in range(ne):
                    add_w8a8_dynamic(mlp + f"experts.{e}.gate_proj", moe_inter, h)
                    add_w8a8_dynamic(mlp + f"experts.{e}.up_proj", moe_inter, h)
                    add_w8a8_dynamic(mlp + f"experts.{e}.down_proj", h, moe_inter)
                add_w8a8_dynamic(mlp + "shared_experts.gate_proj", moe_inter, h)
                add_w8a8_dynamic(mlp + "shared_experts.up_proj", moe_inter, h)
                add_w8a8_dynamic(mlp + "shared_experts.down_proj", h, moe_inter)
        else:
            add_w8a8_dynamic(mlp + "gate_proj", inter, h)
            add_w8a8_dynamic(mlp + "up_proj", inter, h)
            add_w8a8_dynamic(mlp + "down_proj", h, inter)
    return t


def _stub_glm5_next_ops(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, ...]]:
    from xllm.python import kernels
    from xllm.python.models import glm5_next

    format_calls: list[tuple[int, ...]] = []
    monkeypatch.setattr(
        glm5_next, "_get_hc_pre_va_op", lambda: lambda *args: (args[0][:, :, 0], args[2], args[3], args[2])
    )
    monkeypatch.setattr(
        kernels,
        "prepare_quant_weight",
        lambda w: (format_calls.append(tuple(w.shape)), w.transpose(-1, -2).contiguous())[1],
        raising=False,
    )
    monkeypatch.setattr(kernels, "format_cast_nz", lambda w: (format_calls.append(tuple(w.shape)), w)[1], raising=False)
    monkeypatch.setattr(kernels, "hc_post", lambda out, res, post, comb: res, raising=False)
    return format_calls


def test_glm5_next_rolling_weight_capability_and_init_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from xllm.python.models.glm5_next_vl import Glm5NextVLModel

    _stub_glm5_next_ops(monkeypatch)
    assert Glm5NextForCausalLM.supports_rolling_weight({}) is True
    assert Glm5NextForCausalLM.supports_rolling_weight({"is_multimodal": True}) is False
    assert Glm5NextVLModel.supports_rolling_weight({}) is False

    storage = SimpleNamespace(append_layer=lambda *_a: None)
    inactive = Glm5NextForCausalLM(
        _glm5_next_streaming_config(weight_streaming_active=False, weight_streaming_storage=storage)
    )
    assert inactive.model._weight_storage is None
    with pytest.raises(ValueError, match="Native storage bridge"):
        Glm5NextForCausalLM(_glm5_next_streaming_config(weight_streaming_active=True))
    with pytest.raises(ValueError, match="text LLM only"):
        Glm5NextForCausalLM(
            _glm5_next_streaming_config(
                is_multimodal=True, weight_streaming_active=True, weight_streaming_storage=storage
            )
        )


def test_glm5_next_rolling_weight_lifecycle_kda_and_mla(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    format_calls = _stub_glm5_next_ops(monkeypatch)
    base_cfg = _glm5_next_streaming_config()
    resident = Glm5NextForCausalLM(base_cfg)
    tensors = _glm5_next_streaming_checkpoint(resident.cfg)
    resident.load_weights([_StateDict(tensors)])
    resident_format_count = len(format_calls)

    staged: dict[int, list[torch.Tensor]] = {}
    order: list[int] = []

    def append_layer(layer_id: int, weights: list[torch.Tensor]) -> None:
        assert all(w.numel() > 0 and w.device.type == "cpu" for w in weights)
        order.append(layer_id)
        staged[layer_id] = [w.clone() for w in weights]

    streamed = Glm5NextForCausalLM(
        _glm5_next_streaming_config(
            weight_streaming_active=True,
            weight_streaming_storage=SimpleNamespace(append_layer=append_layer),
            weight_streaming_resident_prefix_layers=1,
        )
    )
    assert [layer.weight_streaming_active for layer in streamed.model.layers] == [False, True, True, True]
    assert not streamed.model.layers[0].input_layernorm.weight.is_meta
    for layer in streamed.model.layers[1:]:
        assert all(tensor.is_meta for tensor in layer.weight_binding().tensors())
    assert streamed.model.layers[1].self_attn.forget_gate.A_log.dtype == torch.float32
    comm_ctx = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    streamed.model.layers[1].mlp.register_buffer("mega_moe_context", comm_ctx, persistent=False)
    streamed.load_weights([_StateDict(tensors)])

    assert order == [0, 1, 2, 3] and len(format_calls) == 2 * resident_format_count
    assert streamed.model.layers[0].input_layernorm.weight.device.type == "cpu"
    assert streamed.model.layers[1].self_attn.conv_weight_t.device.type == "meta"
    assert streamed.model.layers[1].self_attn._fg_b_weight.device.type == "meta"
    assert streamed.model.layers[1].self_attn.o_proj._w8a8.deq_scale.device.type == "meta"
    assert streamed.model.layers[1].mlp.experts_w13.device.type == "meta"
    assert streamed.model.layers[1].mlp.mega_moe_context is comm_ctx
    assert streamed.model.layers[2].self_attn._qkv_a_weight.device.type == "meta"
    assert streamed.model.layers[2].self_attn.W_UK.device.type == "meta"
    assert streamed.model.layers[2].self_attn.indexer._head_weight_f32.device.type == "meta"
    assert streamed.model.layers[2].mlp.experts.gate_up_proj.device.type == "meta"
    assert streamed.model.layers[3].attn_hc._fn_compute.device.type == "meta"
    assert streamed.model.layers[3].self_attn.q_a_proj._w8a8.weight_scale.device.type == "meta"

    next_views = {i: [w.clone() for w in staged[i]] for i in (1, 2, 3)}
    binder = streamed.prepare_streamed_weight_bindings({i: [staged[i], next_views[i]] for i in (1, 2, 3)})
    assert streamed.model._weight_storage is None and not streamed.model._weight_bindings

    binder([0, 0, 0])
    assert len(format_calls) == 2 * resident_format_count
    for i, (actual, expected) in enumerate(zip(streamed.model.layers, resident.model.layers, strict=True)):
        for got, ref in zip(actual.weight_binding().tensors(), expected.weight_binding().tensors(), strict=True):
            torch.testing.assert_close(got, ref)
        if i >= 1:
            assert [w.data_ptr() for w in actual.weight_binding().tensors()] == [w.data_ptr() for w in staged[i]]

    resident_ln, slot0_w13 = streamed.model.layers[0].input_layernorm.weight, streamed.model.layers[1].mlp.experts_w13
    binder([1, 1, 1])
    assert streamed.model.layers[0].input_layernorm.weight is resident_ln
    assert streamed.model.layers[1].mlp.mega_moe_context is comm_ctx
    for i in (1, 2, 3):
        assert [w.data_ptr() for w in streamed.model.layers[i].weight_binding().tensors()] == [
            w.data_ptr() for w in next_views[i]
        ]
    binder([0, 0, 0])
    assert streamed.model.layers[1].mlp.experts_w13 is slot0_w13


def test_glm5_next_rolling_weight_sync_order(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from xllm.python.model_executor.forward_context import ForwardContext, forward_context, wait_for_layer_cache

    _stub_glm5_next_ops(monkeypatch)
    cfg = _glm5_next_streaming_config(
        num_hidden_layers=2,
        first_k_dense_replace=2,
        linear_attn_config={"num_heads": 2, "head_dim": 4, "short_conv_kernel_size": 4, "full_attn_layers": [1]},
        indexer_types=["full", "full"],
    )
    model = Glm5NextForCausalLM(cfg).model
    model.layers[0].weight_streaming_active, model.layers[1].weight_streaming_active = False, True
    calls: list[str] = []
    recorded: list[int] = []
    for i, layer in enumerate(model.layers):
        layer.attn_hc.forward = lambda h, i=i: (calls.append(f"hc:{i}"), (h, h, h[:, :, 0]))[1]
        layer.input_layernorm.forward = lambda h, i=i: (calls.append(f"norm:{i}"), h)[1]
        layer.self_attn.forward = lambda h, *a, i=i, **kw: (wait_for_layer_cache(i), calls.append(f"attn:{i}"), h)[2]
        layer.ffn_hc.forward = lambda h: (h, h, h[:, :, 0])
        layer.post_attention_layernorm.forward = lambda h: h
        layer.mlp.forward = lambda h, *a, **kw: h
    model.norm.forward = lambda h: h
    context = ForwardContext(
        attention_backend=None,
        device=torch.device("cpu"),
        metadata=SimpleNamespace(),
        layer_caches=[],
        weight_stream_synchronizer=SimpleNamespace(
            wait_layer=lambda i: calls.append(f"weights:{i}"),
            record_layer=lambda i: calls.append(f"consumed:{i}"),
        ),
        layer_load_context=SimpleNamespace(synchronize_layer=lambda i: calls.append(f"cache:{i}")),
        layer_synchronizer=SimpleNamespace(record_event=lambda i: (recorded.append(i), True)[1]),
    )
    with forward_context(context):
        model(torch.tensor([1, 2]), torch.tensor([0, 1]))
    assert calls == [
        "hc:0",
        "norm:0",
        "cache:0",
        "attn:0",
        "consumed:0",
        "weights:1",
        "hc:1",
        "norm:1",
        "cache:1",
        "attn:1",
        "consumed:1",
    ]
    assert recorded == [0, 1]
