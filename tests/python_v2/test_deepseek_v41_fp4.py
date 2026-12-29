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

from __future__ import annotations

import pytest
import torch

from xllm.python_v2.platforms.musa.models.deepseek_v41_config import DeepseekV41Config
from xllm.python_v2.platforms.musa.models.deepseek_v41_moe import (
    FP4_WEIGHT_GROUP,
    DeepseekV41MoE,
    dequant_mxfp4_weight,
    factor_fp4_scales_2d,
)


def _has_musa_fp4_ops() -> bool:
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        return False
    return hasattr(torch.ops, "xllm_ops") and hasattr(torch.ops.xllm_ops, "deepseek_v41_fp4_forward_raw_decode")


def _make_random_fp4_expert_weights(
    num_experts: int,
    hidden: int,
    inter: int,
    *,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Random packed E2M1 nibbles (values in [0..15] for low/high nibble).
    w_gu = torch.randint(-128, 128, (num_experts, 2 * inter, hidden // 2), dtype=torch.int8, generator=g)
    w_dn = torch.randint(-128, 128, (num_experts, hidden, inter // 2), dtype=torch.int8, generator=g)
    # Realistic UE8M0 exponents with per-row span <= 6 (well inside lossless [-8,+6] window).
    gu_base = torch.randint(120, 127, (num_experts, 2 * inter, 1), dtype=torch.int32, generator=g)
    gu_off = torch.randint(0, 6, (num_experts, 2 * inter, hidden // FP4_WEIGHT_GROUP), dtype=torch.int32, generator=g)
    s_gu_raw = (gu_base + gu_off).to(torch.uint8)
    dn_base = torch.randint(120, 127, (num_experts, hidden, 1), dtype=torch.int32, generator=g)
    dn_off = torch.randint(0, 6, (num_experts, hidden, inter // FP4_WEIGHT_GROUP), dtype=torch.int32, generator=g)
    s_dn_raw = (dn_base + dn_off).to(torch.uint8)

    gu_res_list, gu_epi_list = [], []
    dn_res_list, dn_epi_list = [], []
    for e in range(num_experts):
        r_gu, e_gu = factor_fp4_scales_2d(s_gu_raw[e])
        r_dn, e_dn = factor_fp4_scales_2d(s_dn_raw[e])
        gu_res_list.append(r_gu)
        gu_epi_list.append(e_gu)
        dn_res_list.append(r_dn)
        dn_epi_list.append(e_dn)
    return (
        w_gu.to(device).contiguous(),
        torch.stack(gu_res_list, dim=0).to(device).contiguous(),
        torch.stack(gu_epi_list, dim=0).to(device).contiguous(),
        w_dn.to(device).contiguous(),
        torch.stack(dn_res_list, dim=0).to(device).contiguous(),
        torch.stack(dn_epi_list, dim=0).to(device).contiguous(),
    )


def _interleave_blk8(
    w_gu: torch.Tensor, gu_res: torch.Tensor, gu_epi: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    e, two_i, wk = w_gu.shape
    nb = (two_i // 2) // 8
    rk = gu_res.size(2)
    w_out = w_gu.view(e, 2, nb, 8, wk).permute(0, 2, 1, 3, 4).contiguous().view(e, two_i, wk)
    r_out = gu_res.view(e, 2, nb, 8, rk).permute(0, 2, 1, 3, 4).contiguous().view(e, two_i, rk)
    e_out = gu_epi.view(e, 2, nb, 8).permute(0, 2, 1, 3).contiguous().view(e, two_i)
    return w_out, r_out, e_out


def _reference_mxfp4_moe(
    hidden: torch.Tensor,
    expert_ids: torch.Tensor,
    route_weights: torch.Tensor,
    w_gu_raw: torch.Tensor,
    gu_res_raw: torch.Tensor,
    gu_epi_raw: torch.Tensor,
    w_dn: torch.Tensor,
    dn_res: torch.Tensor,
    dn_epi: torch.Tensor,
    first_expert: int,
    limit: float,
) -> torch.Tensor:
    rows, width = hidden.shape
    num_experts = w_gu_raw.size(0)
    half_i = w_gu_raw.size(1) // 2
    x_f32 = hidden.float().cpu()
    ids_cpu = expert_ids.cpu()
    rw_cpu = route_weights.float().cpu()
    out = torch.zeros((rows, width), dtype=torch.float32)
    for local_e in range(num_experts):
        matches = (ids_cpu == (first_expert + local_e)).nonzero(as_tuple=False)
        if matches.numel() == 0:
            continue
        tok_idx = matches[:, 0]
        slot_idx = matches[:, 1]
        gu_w = dequant_mxfp4_weight(
            w_gu_raw[local_e].cpu(), gu_res_raw[local_e].cpu(), gu_epi_raw[local_e].cpu(), dtype=torch.float32
        )
        dn_w = dequant_mxfp4_weight(
            w_dn[local_e].cpu(), dn_res[local_e].cpu(), dn_epi[local_e].cpu(), dtype=torch.float32
        )
        gu = torch.nn.functional.linear(x_f32.index_select(0, tok_idx), gu_w)
        gate = gu[:, :half_i].clamp(max=limit)
        up = gu[:, half_i:].clamp(min=-limit, max=limit)
        act = torch.nn.functional.silu(gate) * up
        proj = torch.nn.functional.linear(act, dn_w)
        out.index_add_(0, tok_idx, proj * rw_cpu[tok_idx, slot_idx].unsqueeze(1))
    return out


def test_factor_fp4_scales_2d_exact_reconstruction() -> None:
    g = torch.Generator().manual_seed(123)
    base = torch.randint(40, 200, (64, 1), dtype=torch.int32, generator=g)
    span = torch.randint(0, 15, (64, 160), dtype=torch.int32, generator=g)
    raw = (base + span).clamp(1, 254).to(torch.uint8)
    # Guarantee max span <= 14 per row.
    row_max = raw.to(torch.int32).amax(dim=1, keepdim=True)
    raw = torch.maximum(raw.to(torch.int32), row_max - 14).to(torch.uint8)

    res, epi = factor_fp4_scales_2d(raw)
    assert res.dtype == torch.uint8 and res.shape == raw.shape
    assert epi.dtype == torch.float32 and epi.shape == (64,)
    assert int(res.min().item()) >= 119
    assert int(res.max().item()) <= 133

    expected = torch.ldexp(torch.ones(raw.shape, dtype=torch.float32), raw.to(torch.int32) - 127)
    reconstructed = epi.unsqueeze(1) * torch.ldexp(
        torch.ones(res.shape, dtype=torch.float32), res.to(torch.int32) - 127
    )
    assert torch.equal(reconstructed, expected)

    bad_span = torch.tensor([[100, 115]], dtype=torch.uint8)
    with pytest.raises(ValueError, match="exceeds lossless"):
        factor_fp4_scales_2d(bad_span)

    for bad_byte in (0, 255):
        with pytest.raises(ValueError, match="Invalid UE8M0"):
            factor_fp4_scales_2d(torch.tensor([[127, bad_byte]], dtype=torch.uint8))


def test_dequant_mxfp4_weight_exact() -> None:
    # Low nibble 2 -> +1.0, high nibble 11 (0b1011) -> -1.5; scale byte 129 -> 2^2 = 4.0
    packed = torch.full((2, 16), (11 << 4) | 2, dtype=torch.uint8).view(torch.int8)
    raw_scale = torch.full((2, 1), 129, dtype=torch.uint8)
    res, epi = factor_fp4_scales_2d(raw_scale)
    w = dequant_mxfp4_weight(packed, res, epi, dtype=torch.float32)
    assert w.shape == (2, 32)
    assert torch.all(w[:, 0::2] == 4.0)
    assert torch.all(w[:, 1::2] == -6.0)


def test_deepseek_v41_moe_load_weights_native_fp4_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XLLM_DSV41_EXPERT_FORMAT", raising=False)
    cfg = DeepseekV41Config(
        hidden_size=128,
        moe_intermediate_size=64,
        n_routed_experts=4,
        n_activated_experts=2,
        n_layers=1,
        n_heads=8,
        head_dim=64,
        tp_size=1,
        tp_rank=0,
        ep_size=1,
        ep_rank=0,
        engram_layer_ids=(),
        engram_num_embeddings=(),
        compress_ratios=(0,),
    )
    moe = DeepseekV41MoE(cfg, layer_id=0, dtype=torch.bfloat16, device=torch.device("cpu"), eager_shared_bf16=True)

    g = torch.Generator().manual_seed(7)
    w_gu, gu_res, gu_epi, w_dn, dn_res, dn_epi = _make_random_fp4_expert_weights(4, 128, 64, seed=7)
    # Reconstruct raw UE8M0 scales from (res, epi) to mimic raw checkpoint tensors.
    gu_exp_shift = (torch.log2(gu_epi).round().to(torch.int32) + 133).unsqueeze(-1)
    dn_exp_shift = (torch.log2(dn_epi).round().to(torch.int32) + 133).unsqueeze(-1)
    s_gu_raw = (gu_res.to(torch.int32) + gu_exp_shift - 133).to(torch.uint8)
    s_dn_raw = (dn_res.to(torch.int32) + dn_exp_shift - 133).to(torch.uint8)

    sd: dict[str, torch.Tensor] = {
        "layers.0.ffn.gate.weight": torch.randn((4, 128), dtype=torch.bfloat16, generator=g) * 0.05,
        "layers.0.ffn.gate.bias": torch.zeros((4,), dtype=torch.float32),
    }
    for e in range(4):
        sd[f"layers.0.ffn.experts.{e}.w1.weight"] = w_gu[e, :64].clone()
        sd[f"layers.0.ffn.experts.{e}.w1.scale"] = s_gu_raw[e, :64].clone()
        sd[f"layers.0.ffn.experts.{e}.w3.weight"] = w_gu[e, 64:].clone()
        sd[f"layers.0.ffn.experts.{e}.w3.scale"] = s_gu_raw[e, 64:].clone()
        sd[f"layers.0.ffn.experts.{e}.w2.weight"] = w_dn[e].clone()
        sd[f"layers.0.ffn.experts.{e}.w2.scale"] = s_dn_raw[e].clone()
    for name, shape in (("w1", (64, 128)), ("w3", (64, 128)), ("w2", (128, 64))):
        sd[f"layers.0.ffn.shared_experts.{name}.weight"] = torch.zeros(shape, dtype=torch.uint8)
        sd[f"layers.0.ffn.shared_experts.{name}.scale"] = torch.full(
            (shape[0] // 32, shape[1] // 32), 127, dtype=torch.uint8
        )

    loaded, missing = moe.load_weights([sd])
    assert not missing
    assert loaded > 0
    assert moe._is_native_fp4
    assert moe._fp4_blk8
    assert moe.expert_gate_up_scale.numel() == 0
    assert moe.expert_down_scale.numel() == 0
    assert moe.partitioned_prefill_fp8_scale(None, torch.device("cpu")) is None

    # Verify blk8 interleave + CPU reference forward matches independent reference.
    hidden = torch.randn((8, 128), dtype=torch.bfloat16, generator=g) * 0.25
    ids = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3], [0, 3], [1, 2]], dtype=torch.int64)
    weights = torch.full((8, 2), 0.5, dtype=torch.float32)
    actual = moe._forward_fp4_cpu_reference(hidden, ids, weights, output_bf16=False)
    ref = _reference_mxfp4_moe(hidden, ids, weights, w_gu, gu_res, gu_epi, w_dn, dn_res, dn_epi, 0, cfg.swiglu_limit)
    torch.testing.assert_close(actual, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not _has_musa_fp4_ops(), reason="MUSA FP4 xllm_ops unavailable")
def test_musa_fp4_pack_unpack_gate_u8() -> None:
    from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops

    device = torch.device("musa:0")
    g = torch.Generator(device="cpu").manual_seed(11)
    rows, hidden, topk = 32, 5120, 6
    x = (torch.randn((rows, hidden), dtype=torch.bfloat16, generator=g) * 0.5).to(device)
    rw = torch.rand((rows, topk), dtype=torch.float32, generator=g).to(device)
    ids = torch.randint(0, 384, (rows, topk), dtype=torch.int64, generator=g).to(device)

    packed = ops.deepseek_v41_fp4_pack_gather_fp8_gate_u8(x, rw, ids)
    assert packed.dtype == torch.uint8 and packed.size(0) == rows
    assert packed.size(1) % 16 == 0 and packed.size(1) >= hidden + 16
    rw_out, ids_out = ops.deepseek_v41_fp4_unpack_gate_from_packed_u8(packed, hidden, topk)
    assert torch.equal(rw_out, rw)
    assert torch.equal(ids_out, ids)

    # Zero-copy strided [rows, hidden + 16] view must preserve exact quantized bytes & scales.
    standalone = ops.deepseek_v41_fp4_pack_gather_fp8(x)
    assert torch.equal(packed[:, : hidden + 4], standalone[:, : hidden + 4])


@pytest.mark.skipif(not _has_musa_fp4_ops(), reason="MUSA FP4 xllm_ops unavailable")
@pytest.mark.parametrize(
    ("num_experts", "topk", "rows"),
    [
        (48, 6, 6),
        (48, 6, 48),
        (48, 6, 96),
        (48, 6, 192),
        (16, 3, 6),
        (16, 3, 48),
    ],
)
def test_musa_fp4_v4_decode_accuracy_and_graph_parity(num_experts: int, topk: int, rows: int) -> None:
    from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops

    device = torch.device("musa:0")
    hidden_dim, inter_dim = 5120, 2304
    limit = 10.0
    down_scale = 0.25

    w_gu_raw, gu_res_raw, gu_epi_raw, w_dn, dn_res, dn_epi = _make_random_fp4_expert_weights(
        num_experts, hidden_dim, inter_dim, seed=100 + num_experts + rows, device=device
    )
    w_gu_blk8, gu_res_blk8, gu_epi_blk8 = _interleave_blk8(w_gu_raw, gu_res_raw, gu_epi_raw)

    g = torch.Generator(device="cpu").manual_seed(200 + rows)
    x = (torch.randn((rows, hidden_dim), dtype=torch.bfloat16, generator=g) * 0.05).to(device)
    ids = torch.randint(0, num_experts, (rows, topk), dtype=torch.int64, generator=g).to(device)
    rw = torch.softmax(torch.randn((rows, topk), dtype=torch.float32, generator=g), dim=-1).to(device)

    ops.deepseek_v41_fp4_v2_warmup(x, down_scale, "", "")
    dn, rr, mapped_ids, first_e = ops.deepseek_v41_fp4_forward_raw_decode(
        x, ids, w_gu_blk8, gu_res_blk8, gu_epi_blk8, w_dn, dn_res, dn_epi, 0, limit, down_scale, "", "", "", "", True
    )
    actual = ops.deepseek_v41_w4a8_combine(dn, mapped_ids, rr, rw, first_e, True)
    assert torch.isfinite(actual).all()

    ref = _reference_mxfp4_moe(
        x, ids, rw, w_gu_raw, gu_res_raw, gu_epi_raw, w_dn, dn_res, dn_epi, 0, limit
    ).to(device)
    cos = torch.nn.functional.cosine_similarity(actual.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.995, f"E={num_experts} rows={rows} cos_sim={cos:.6f}"

    # Verify MUSA Graph capture + replay is bitwise identical to eager execution.
    if rows <= 48:
        stream = torch.musa.Stream(device=device)
        torch.musa.synchronize(device)
        graph = torch.musa.MUSAGraph()
        with torch.musa.stream(stream):
            # Warmup on capture stream
            dn_w, rr_w, ids_w, fe_w = ops.deepseek_v41_fp4_forward_raw_decode(
                x, ids, w_gu_blk8, gu_res_blk8, gu_epi_blk8, w_dn, dn_res, dn_epi, 0, limit, down_scale, "", "", "", "", True
            )
            _ = ops.deepseek_v41_w4a8_combine(dn_w, ids_w, rr_w, rw, fe_w, True)
            stream.synchronize()
            with torch.musa.graph(graph, stream=stream):
                dn_g, rr_g, ids_g, fe_g = ops.deepseek_v41_fp4_forward_raw_decode(
                    x, ids, w_gu_blk8, gu_res_blk8, gu_epi_blk8, w_dn, dn_res, dn_epi, 0, limit, down_scale, "", "", "", "", True
                )
                out_g = ops.deepseek_v41_w4a8_combine(dn_g, ids_g, rr_g, rw, fe_g, True)
        graph.replay()
        torch.musa.synchronize(device)
        assert torch.equal(out_g, actual), "MUSA Graph replay diverged from eager FP4-v4 decode output"


@pytest.mark.skipif(not _has_musa_fp4_ops(), reason="MUSA FP4 xllm_ops unavailable")
@pytest.mark.parametrize(
    ("rows", "packed_input", "row_align", "compact_max_rows"),
    [
        (64, False, 1, 8192),    # compact v2_fused
        (256, True, 8, 8192),    # compact v2_fused + packed_u8 zero-copy + row_align
        (1536, True, 8, 8192),   # compact MATE gm4 + packed_u8 zero-copy
        (512, True, 8, 64),      # ragged MATE gm3 + fast BF16 combine + packed_u8 zero-copy
    ],
)
def test_musa_fp4_prefill_auto_accuracy(
    rows: int, packed_input: bool, row_align: int, compact_max_rows: int
) -> None:
    from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops
    from xllm.python_v2.platforms.musa.ops.mate.deepseek_v41 import resolve_fp4_mate_dir

    device = torch.device("musa:0")
    num_experts, topk, hidden_dim, inter_dim = 48, 6, 5120, 2304
    limit, down_scale = 10.0, 0.25
    mate_dir = resolve_fp4_mate_dir()

    w_gu_raw, gu_res_raw, gu_epi_raw, w_dn, dn_res, dn_epi = _make_random_fp4_expert_weights(
        num_experts, hidden_dim, inter_dim, seed=300 + rows, device=device
    )
    w_gu_blk8, gu_res_blk8, gu_epi_blk8 = _interleave_blk8(w_gu_raw, gu_res_raw, gu_epi_raw)

    g = torch.Generator(device="cpu").manual_seed(400 + rows)
    x = (torch.randn((rows, hidden_dim), dtype=torch.bfloat16, generator=g) * 0.05).to(device)
    ids = torch.randint(0, num_experts, (rows, topk), dtype=torch.int64, generator=g).to(device)
    rw = torch.softmax(torch.randn((rows, topk), dtype=torch.float32, generator=g), dim=-1).to(device)

    if packed_input:
        packed = ops.deepseek_v41_fp4_pack_gather_fp8_gate_u8(x, rw, ids)
        rw, ids = ops.deepseek_v41_fp4_unpack_gate_from_packed_u8(packed, hidden_dim, topk)
        inp = packed[:, : hidden_dim + 16]
    else:
        inp = x

    actual = ops.deepseek_v41_fp4_forward_prefill_auto(
        inp,
        ids,
        rw,
        w_gu_blk8,
        gu_res_blk8,
        gu_epi_blk8,
        w_dn,
        dn_res,
        dn_epi,
        0,
        limit,
        down_scale,
        mate_dir,
        "",
        "",
        "",
        True,
        True,
        compact_max_rows,
        row_align,
    )
    expected_rows = ((rows + row_align - 1) // row_align) * row_align
    assert actual.shape == (expected_rows, hidden_dim)
    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    if expected_rows > rows:
        assert torch.all(actual[rows:] == 0)

    # Check accuracy on first 64 rows to keep reference fast on CPU.
    sample_n = min(rows, 64)
    ref = _reference_mxfp4_moe(
        x[:sample_n], ids[:sample_n], rw[:sample_n], w_gu_raw, gu_res_raw, gu_epi_raw, w_dn, dn_res, dn_epi, 0, limit
    ).to(device)
    cos = torch.nn.functional.cosine_similarity(actual[:sample_n].float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.995, f"rows={rows} packed={packed_input} cos_sim={cos:.6f}"
