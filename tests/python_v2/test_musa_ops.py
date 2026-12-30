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

import ast
import itertools
import math
import os
import socket
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

try:
    import xllm_export  # noqa: F401
except ModuleNotFoundError:
    pass


def _has_musa() -> bool:
    return hasattr(torch, "musa") and torch.musa.is_available()


def _has_mp31_musa() -> bool:
    return _has_musa() and tuple(torch.musa.get_device_capability()) == (3, 1)


def test_python_v2_musa_has_no_legacy_xllm_python_imports() -> None:
    musa_root = Path(__file__).resolve().parents[2] / "xllm" / "python_v2" / "platforms" / "musa"
    offenders: list[str] = []
    for py_file in sorted(musa_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "xllm.python" or alias.name.startswith("xllm.python."):
                        offenders.append(f"{py_file}:{node.lineno}:{alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "xllm.python" or node.module.startswith("xllm.python."):
                    offenders.append(f"{py_file}:{node.lineno}:{node.module}")
    assert offenders == [], f"Found legacy xllm.python imports: {offenders}"


def test_grouped_q_gate_reorder_equivalence() -> None:
    from xllm.python_v2.platforms.musa.models.qwen3_5 import _reorder_q_gate_rows

    torch.manual_seed(0)
    num_heads, head_dim, hidden = 12, 256, 512
    x = torch.randn(8, hidden, dtype=torch.bfloat16)
    w_hf = torch.randn(2 * num_heads * head_dim, hidden, dtype=torch.bfloat16)
    qkv_hf = torch.nn.functional.linear(x, w_hf)
    q_ref, g_ref = qkv_hf.view(-1, num_heads, 2 * head_dim).chunk(2, dim=-1)

    w_grouped = _reorder_q_gate_rows(w_hf, num_heads, head_dim)
    qkv_grouped = torch.nn.functional.linear(x, w_grouped)
    q_got, g_got = qkv_grouped.split(num_heads * head_dim, dim=-1)
    torch.testing.assert_close(q_got.view_as(q_ref), q_ref, rtol=0, atol=0)
    torch.testing.assert_close(g_got.view_as(g_ref), g_ref, rtol=0, atol=0)

    # Also verify FP8 block scale row reorder matches dequantized weights
    s_hf = torch.rand(2 * num_heads * (head_dim // 128), hidden // 128, dtype=torch.float32) + 0.1
    s_grouped = _reorder_q_gate_rows(s_hf, num_heads, head_dim // 128)
    s_exp_ref = s_hf.view(num_heads, 2, head_dim // 128, -1).transpose(0, 1).reshape_as(s_hf)
    torch.testing.assert_close(s_grouped, s_exp_ref, rtol=0, atol=0)


def test_cpu_reshape_paged_cache_fp8_saturation_and_nan() -> None:
    from xllm.python_v2.platforms.musa.ops.cache import reshape_paged_cache

    k_cache = torch.zeros((2, 4, 2, 4), dtype=torch.float8_e4m3fn)
    v_cache = torch.zeros((2, 4, 2, 4), dtype=torch.float8_e4m3fn)
    keys = torch.tensor([[[1000.0, -1000.0, float("nan"), 1.5], [-448.0, 448.0, 0.0, -0.5]]], dtype=torch.bfloat16)
    values = keys.clone()
    slot_mapping = torch.tensor([1], dtype=torch.int32)
    reshape_paged_cache(slot_mapping, keys, values, k_cache, v_cache)
    written_k = k_cache[0, 1]
    assert written_k[0, 0].float().item() == 448.0
    assert written_k[0, 1].float().item() == -448.0
    assert torch.isnan(written_k[0, 2]).item()
    assert not torch.isnan(written_k[0, 0]).item()


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_query_cast_and_gather_fp8_paged_kv_contiguous() -> None:
    dev = torch.device("musa", 0)
    torch.manual_seed(1)
    q = torch.randn(4, 12, 256, dtype=torch.bfloat16, device=dev) * 2.0
    q[0, 0, 0] = 900.0
    q[0, 0, 1] = -900.0
    q[0, 0, 2] = float("nan")
    q_fp8 = torch.ops.xllm_ops.query_cast_fp8_e4m3(q)
    assert q_fp8.dtype == torch.float8_e4m3fn
    assert q_fp8[0, 0, 0].float().item() == 448.0
    assert q_fp8[0, 0, 1].float().item() == -448.0
    assert torch.isnan(q_fp8[0, 0, 2]).item()

    # gather_fp8_paged_kv_contiguous bounds and values
    page_size, kv_heads, hd = 64, 2, 256
    k_cache = (torch.randn(6, page_size, kv_heads, hd, dtype=torch.bfloat16, device=dev) * 0.5).to(torch.float8_e4m3fn)
    v_cache = (torch.randn(6, page_size, kv_heads, hd, dtype=torch.bfloat16, device=dev) * 0.5).to(torch.float8_e4m3fn)
    page_table = torch.tensor([[3, 1, 5]], dtype=torch.int32, device=dev)
    seqused_k = torch.tensor([140], dtype=torch.int32, device=dev)
    k_contig, v_contig = torch.ops.xllm_ops.gather_fp8_paged_kv_contiguous(k_cache, v_cache, page_table, seqused_k)
    assert k_contig.shape[1] == 4 * page_size  # rounded up to even blocks = 4
    expected_k = torch.cat([k_cache[3], k_cache[1], k_cache[5][: 140 - 128]], dim=0)
    expected_v = torch.cat([v_cache[3], v_cache[1], v_cache[5][: 140 - 128]], dim=0)
    torch.testing.assert_close(k_contig[0, :140].float(), expected_k.float(), rtol=0, atol=0)
    torch.testing.assert_close(v_contig[0, :140].float(), expected_v.float(), rtol=0, atol=0)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_fused_qk_norm_rope_and_fp8_mrope() -> None:
    from xllm.python_v2.platforms.musa.ops.tilelang.gemma_qk_norm_rope import fused_qk_norm_rope

    dev = torch.device("musa", 0)
    torch.manual_seed(2)
    t, nq, nkv, hd, rdim, eps = 6, 12, 2, 256, 64, 1e-6
    qkv = torch.randn(t, (2 * nq + 2 * nkv) * hd, dtype=torch.bfloat16, device=dev)
    qw = torch.randn(hd, dtype=torch.bfloat16, device=dev) * 0.1
    kw = torch.randn(hd, dtype=torch.bfloat16, device=dev) * 0.1
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rdim, 2, dtype=torch.float32, device=dev) / rdim))
    pos_grid = torch.arange(64, dtype=torch.float32, device=dev)[:, None] * inv_freq[None, :]
    cos_sin = torch.cat([pos_grid.cos(), pos_grid.sin()], dim=-1).to(torch.bfloat16).contiguous()

    # 1D with cache write (GemmaRMSNorm offset=1 because k_head_offset = 2 * nq)
    pos1d = torch.tensor([0, 3, 5, 7, 11, 13], dtype=torch.int64, device=dev)
    slots = torch.tensor([2, 5, 10, 64, 65, 70], dtype=torch.int32, device=dev)
    kc_bf16 = torch.zeros(2, 64, nkv, hd, dtype=torch.bfloat16, device=dev)
    vc_bf16 = torch.zeros(2, 64, nkv, hd, dtype=torch.bfloat16, device=dev)
    qkv_bf16 = qkv.clone()
    torch.ops.xllm_ops.fused_qk_norm_rope_with_cache(
        qkv_bf16, nq, nkv, hd, eps, qw, kw, cos_sin, False, pos1d, 2 * nq, kc_bf16, vc_bf16, slots
    )
    # Gate and V slices unchanged
    torch.testing.assert_close(qkv_bf16[:, nq * hd : 2 * nq * hd], qkv[:, nq * hd : 2 * nq * hd], rtol=0, atol=0)
    torch.testing.assert_close(qkv_bf16[:, (2 * nq + nkv) * hd :], qkv[:, (2 * nq + nkv) * hd :], rtol=0, atol=0)
    # K/V written to paged cache
    k_slice = qkv_bf16[:, 2 * nq * hd : (2 * nq + nkv) * hd].view(t, nkv, hd)
    v_slice = qkv_bf16[:, (2 * nq + nkv) * hd :].view(t, nkv, hd)
    for idx, slot in enumerate(slots.tolist()):
        blk, off = divmod(slot, 64)
        torch.testing.assert_close(kc_bf16[blk, off], k_slice[idx], rtol=0, atol=0)
        torch.testing.assert_close(vc_bf16[blk, off], v_slice[idx], rtol=0, atol=0)

    # Reference 1D GemmaRMSNorm + Neox RoPE
    def ref_norm_rope(vec, w, pos_ids):
        f = vec.float()
        rstd = torch.rsqrt(f.square().mean(-1, keepdim=True) + eps)
        normed = (f * rstd * (1.0 + w.float())).to(torch.bfloat16).float()
        rot = normed[..., :rdim]
        half = rdim // 2
        c = cos_sin[pos_ids, :half].float().unsqueeze(1)
        s = cos_sin[pos_ids, half:].float().unsqueeze(1)
        x1, x2 = rot[..., :half], rot[..., half:]
        out = normed.clone()
        out[..., :half] = x1 * c - x2 * s
        out[..., half:rdim] = x2 * c + x1 * s
        return out.to(torch.bfloat16)

    q_ref = ref_norm_rope(qkv[:, : nq * hd].view(t, nq, hd), qw, pos1d)
    k_ref = ref_norm_rope(qkv[:, 2 * nq * hd : (2 * nq + nkv) * hd].view(t, nkv, hd), kw, pos1d)
    torch.testing.assert_close(qkv_bf16[:, : nq * hd].view(t, nq, hd), q_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(k_slice, k_ref, rtol=1e-2, atol=2e-2)

    expected, fused = qkv.clone(), qkv.clone()
    fused_qk_norm_rope(expected, qw, kw, cos_sin, pos1d, nq, nkv, True, eps)
    mapping = slots.clone()
    mapping[1] = -1
    keys, values = torch.zeros_like(kc_bf16), torch.zeros_like(vc_bf16)
    assert fused_qk_norm_rope(fused, qw, kw, cos_sin, pos1d, nq, nkv, True, eps, paged_cache=(mapping, keys, values))
    torch.testing.assert_close(fused, expected, rtol=0, atol=0)
    for cache, source in zip((keys, values), expected[:, 2 * nq * hd :].chunk(2, dim=1), strict=True):
        reference = torch.zeros_like(cache)
        valid = mapping >= 0
        reference.view(-1, nkv, hd)[mapping[valid].long()] = source[valid].view(-1, nkv, hd)
        torch.testing.assert_close(cache, reference, rtol=0, atol=0)

    # 2D mRoPE FP8 with cache write
    pos2d = torch.randint(0, 32, (3, t), dtype=torch.int64, device=dev)
    kc_fp8 = torch.zeros(2, 64, nkv, hd, dtype=torch.float8_e4m3fn, device=dev)
    vc_fp8 = torch.zeros(2, 64, nkv, hd, dtype=torch.float8_e4m3fn, device=dev)
    q_bf16_2d, k_bf16_2d = torch.ops.xllm_ops.fused_qk_norm_partial_mrope(
        qkv, nq, nkv, hd, rdim, eps, qw, kw, cos_sin, pos2d, 2 * nq, [11, 11, 10], True
    )
    q_fp8_2d, _ = torch.ops.xllm_ops.fused_qk_norm_partial_mrope_fp8(
        qkv, nq, nkv, hd, rdim, eps, qw, kw, cos_sin, pos2d, 2 * nq, [11, 11, 10], True, kc_fp8, vc_fp8, slots
    )
    torch.testing.assert_close(
        q_fp8_2d.float(), q_bf16_2d.clamp(-448, 448).to(torch.float8_e4m3fn).float(), rtol=0, atol=0
    )
    for idx, slot in enumerate(slots.tolist()):
        blk, off = divmod(slot, 64)
        torch.testing.assert_close(
            kc_fp8[blk, off].float(),
            k_bf16_2d[idx].view(nkv, hd).clamp(-448, 448).to(torch.float8_e4m3fn).float(),
            rtol=0,
            atol=0,
        )


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_fp8_quant_kernels_and_fa3_gate_quant() -> None:
    from xllm.python_v2.platforms.musa.ops.attention.fa3_fp8_gate_quant import fa3_fp8_contig_gqa6_gate_quant
    from xllm.python_v2.platforms.musa.ops.normalization import fast_rms_norm_gated_fp8
    from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import quantize_swiglu_fp8

    dev = torch.device("musa", 0)
    torch.manual_seed(3)

    # 1. fused_mul_sigmoid_gate_quant_fp8
    x = torch.randn(4, 3072, dtype=torch.bfloat16, device=dev)
    g = torch.randn(4, 3072, dtype=torch.bfloat16, device=dev)
    oq, os_ = torch.ops.xllm_ops.fused_mul_sigmoid_gate_quant_fp8(x, g)
    ref_y = (x * torch.sigmoid(g.float()).to(torch.bfloat16)).float().view(4, 24, 128)
    # Match rounding in kernel: float(bf16(float(x) * sigmoid(float(g))))
    ref_bf16 = (x.float() * torch.sigmoid(g.float())).to(torch.bfloat16).float().view(4, 24, 128)
    ref_s = (ref_bf16.abs().amax(dim=-1) / 448.0).clamp(min=1e-10)
    ref_q = (ref_bf16 / ref_s.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(4, 3072)
    torch.testing.assert_close(oq.float(), ref_q.float(), rtol=0, atol=0)
    torch.testing.assert_close(os_, ref_s, rtol=1e-5, atol=1e-6)

    # 2. quantize_swiglu_fp8 -> fused_swiglu_quant_fp8
    gu = torch.randn(4, 2 * 4352, dtype=torch.bfloat16, device=dev)
    sq, ss = quantize_swiglu_fp8(gu)
    assert sq.shape == (4, 4352) and sq.dtype == torch.float8_e4m3fn
    assert ss.shape == (4, 4352 // 128) and ss.dtype == torch.float32
    deq = (sq.float().view(4, -1, 128) * ss.unsqueeze(-1)).view(4, 4352)
    g_part, u_part = gu.chunk(2, dim=-1)
    sw_ref = torch.nn.functional.silu(g_part.float()) * u_part.float()
    assert torch.nn.functional.cosine_similarity(deq.flatten(), sw_ref.flatten(), dim=0).item() > 0.995

    # 3. rms_norm_gated_fp8 -> fused_gated_rms_norm_quant_fp8
    out_3d = torch.randn(4, 12, 128, dtype=torch.bfloat16, device=dev)
    z_3d = torch.randn(4, 12, 128, dtype=torch.bfloat16, device=dev)
    w = torch.randn(128, dtype=torch.bfloat16, device=dev)
    rq, rs = fast_rms_norm_gated_fp8(out_3d, z_3d, w, 1e-6)
    assert rq.shape == (4, 12 * 128) and rq.dtype == torch.float8_e4m3fn
    assert rs.shape == (4, 12) and rs.dtype == torch.float32

    # 4. fa3_fp8_contig_gqa6_gate_quant vs unfused flash_attn_varlen_func + mul_sigmoid_gate_quant
    from mate.mha_interface import flash_attn_varlen_func

    sq_len, nq, nkv, hd = 256, 12, 2, 256
    q = (torch.randn(sq_len, nq, hd, dtype=torch.bfloat16, device=dev) * 0.5).to(torch.float8_e4m3fn)
    k = (torch.randn(1, sq_len, nkv, hd, dtype=torch.bfloat16, device=dev) * 0.5).to(torch.float8_e4m3fn)
    v = (torch.randn(1, sq_len, nkv, hd, dtype=torch.bfloat16, device=dev) * 0.5).to(torch.float8_e4m3fn)
    qkv_buf = torch.randn(sq_len, 2 * nq * hd + 2 * nkv * hd, dtype=torch.bfloat16, device=dev)
    gate = qkv_buf[:, nq * hd : 2 * nq * hd]
    cu = torch.tensor([0, sq_len], dtype=torch.int32, device=dev)
    seq_k = torch.tensor([sq_len], dtype=torch.int32, device=dev)
    scale = hd**-0.5

    fq, fs = fa3_fp8_contig_gqa6_gate_quant(q, k, v, cu, seq_k, sq_len, scale, gate)
    unfused = flash_attn_varlen_func(q, k[0], v[0], cu, cu, sq_len, sq_len, softmax_scale=scale, causal=True).reshape(
        sq_len, nq * hd
    )
    uq, us = torch.ops.xllm_ops.fused_mul_sigmoid_gate_quant_fp8(unfused, gate)
    deq_f = (fq.float().view(sq_len, -1, 128) * fs.unsqueeze(-1)).flatten()
    deq_u = (uq.float().view(sq_len, -1, 128) * us.unsqueeze(-1)).flatten()
    assert torch.nn.functional.cosine_similarity(deq_f, deq_u, dim=0).item() > 0.999


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_qwen4_qsa_select_slots_keeps_earliest_ties_and_tail() -> None:
    device = torch.device("musa", 0)
    for pages, lengths in ((32, [0, 2048, 2053, 4095] * 8), (513, [65539, 65540, 65541])):
        table = torch.arange(pages - 1, -1, -1, dtype=torch.int32).repeat(len(lengths), 1)
        cache = torch.zeros(pages, 128, 1, 128, dtype=torch.bfloat16, device=device)
        query = torch.zeros(len(lengths), 4, 128, dtype=torch.bfloat16, device=device)
        sizes = torch.tensor(lengths, device=device, dtype=torch.int32)
        blocks = table.to(device)
        actual = torch.ops.xllm_ops.qwen4_qsa_select_slots(query, cache, blocks, sizes, sizes // 4)
        scores, candidates = torch.ops.xllm_ops.qwen4_qsa_candidates(query, cache, blocks, sizes // 4)
        chosen = candidates.gather(1, scores.topk(512).indices)
        ordered = torch.ops.xllm_ops.qwen4_qsa_map_slots(chosen, blocks, sizes, sizes // 4, None, 128, 4)
        torch.testing.assert_close(actual, ordered, rtol=0, atol=0)
        expected = torch.full((len(lengths), 2051), -1, dtype=torch.int32)
        for row, length in enumerate(lengths):
            complete = length - length % 4
            logical = torch.cat((torch.arange(min(complete, 2048)), torch.arange(complete, length)))
            expected[row, : len(logical)] = table[row, logical // 128] * 128 + (logical % 128).int()
        torch.testing.assert_close(actual.cpu().sort().values, expected.sort().values, rtol=0, atol=0)

        queries = torch.zeros(len(lengths), 8, 256, dtype=torch.bfloat16, device=device)
        slot_values = torch.arange(pages * 128) % 17 - 8
        values = slot_values.to(device=device, dtype=torch.bfloat16)[:, None, None].expand(-1, 1, 256).contiguous()
        output = torch.ops.xllm_ops.qwen4_qsa_sparse_attention(
            queries, torch.zeros_like(values), values, actual, 0.0625
        )
        valid = expected >= 0
        sums = slot_values[expected].masked_fill(~valid, 0).sum(dim=1)
        means = (sums / valid.sum(dim=1).clamp_min(1)).bfloat16()
        torch.testing.assert_close(output.cpu(), means[:, None, None].expand_as(output), rtol=0, atol=0)

    dots = torch.zeros(3, 4, 12289, dtype=torch.bfloat16)
    dots[0, 0, :1024] = 4.21875
    dots[0, 0, 512:1024] = 64
    dots[1, 0, :1024] = 1
    dots[1, 1, 512:1024] = 1 / 1024
    keys = (torch.arange(2048) * 37) % 2048 + 1
    dots[2, 0, :2048] = 1
    dots[2, 1, :2048] = (keys >> 8) * 2**-15
    dots[2, 2, :2048] = ((keys >> 4) & 15) * 2**-19
    dots[2, 3, :2048] = (keys & 15) * 2**-23
    lengths = torch.tensor([4096, 4096, 8192], device=device, dtype=torch.int32)
    pages = torch.arange(64, device=device, dtype=torch.int32).repeat(3, 1)
    slots = torch.empty(3, 513, device=device, dtype=torch.int32)
    reference = dots.float().sum(1).topk(513)
    assert (reference.values[:, 511] > reference.values[:, 512]).all()
    expected = reference.indices[:, :512].sort().values.int() * 4 + 3
    for scores in (dots[:, :, :2048], dots):
        torch.ops.xllm_ops.qwen4_qsa_mqa_topk_map_slots(
            scores.contiguous().to(device),
            torch.empty(3, scores.size(-1), device=device, dtype=torch.float32),
            torch.zeros_like(lengths),
            pages,
            lengths,
            lengths // 4,
            None,
            slots,
            128,
            4,
        )
        torch.testing.assert_close(slots.cpu()[:, :512].sort().values, expected, rtol=0, atol=0)
        assert (slots[:, 512] == -1).all()

    cache = torch.zeros(64, 128, 1, 128, dtype=torch.bfloat16)
    cache[:, 3::4, 0, 0] = (keys >> 7).view(64, 32)
    cache[:, 3::4, 0, 1] = (keys & 127).view(64, 32)
    query = torch.zeros(1, 4, 128, dtype=torch.bfloat16)
    query[0, 0, 0] = 128
    query[0, 0, 1] = 1
    actual = torch.ops.xllm_ops.qwen4_qsa_select_slots(
        query.to(device), cache.to(device), pages[-1:], lengths[-1:], lengths[-1:] // 4
    )
    ordered = keys.topk(512).indices.int() * 4
    torch.testing.assert_close(actual.cpu()[0, :2048:4], ordered, rtol=0, atol=0)


def _qsa_prefill_metadata(keys, values, table, widths, lengths):
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata

    return PagedAttentionMetadata(
        caches={0: (keys, values)},
        slot_mapping=table.new_empty(sum(widths)),
        block_table=table,
        kv_seq_lens=table.new_tensor(lengths),
        cu_seqlens=table.new_tensor(tuple(itertools.accumulate(widths, initial=0))),
        query_lengths=widths,
        kv_lengths=lengths,
        max_query_len=max(widths),
        max_seq_len=max(lengths),
        is_prefill=True,
    )


def test_qsa_mixed_verify_uses_per_request_query_width(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from xllm.python_v2.platforms.musa.execution_metadatas.qsa_metadata import PagedQsaRows, QsaMetadata
    from xllm.python_v2.platforms.musa.ops.attention import fa3_kernels
    from xllm.python_v2.platforms.musa.ops.attention.qsa import _paged_qsa_prefill

    table = torch.arange(4, dtype=torch.int32)[:, None]
    keys = torch.empty(4, 128, 1, 256, dtype=torch.bfloat16)
    query = keys.new_empty(16, 8, 256)
    meta = _qsa_prefill_metadata(keys, keys, table, (4,) * 4, (128, 0, 96, 0))
    meta.is_prefill = False
    batch = PagedQsaRows(slice(0, 16), table, meta.cu_seqlens, meta.kv_seq_lens, 128)
    plan, attend = Mock(), Mock(return_value=query)
    monkeypatch.setattr(fa3_kernels, "prepare_paged_prefill_scheduler", plan)
    monkeypatch.setattr(fa3_kernels, "paged_prefill_attention", attend)
    _paged_qsa_prefill(query, keys, keys, batch, meta, 0.0625)
    assert plan.call_args.args[3] == attend.call_args.args[6] == 4
    meta.kv_seq_lens = table.new_tensor([2048, 2049, 2051, 2052])
    selection = QsaMetadata({}, 4)
    selection.prepare_mixed_decode(meta, 2048)
    assert selection.dense_lengths.tolist() == [2048, 2049, 2051, 0]
    mask = selection.dense_mask.view(4, 4)
    assert mask.tolist() == [[index < count for index in range(4)] for count in (4, 3, 1, 0)]


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
@torch.no_grad()
def test_fa3_batch_invariant_decode_scheduler_and_combine_matches_c1() -> None:
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
    from xllm.python_v2.platforms.musa.execution_metadatas.qsa_metadata import PagedQsaRows
    from xllm.python_v2.platforms.musa.ops.attention import fa3_kernels, qwen4_fa3

    dev = torch.device("musa", 0)
    torch.manual_seed(0)
    num_pages, page_size, kv_heads, dim = 64, 128, 2, 256
    key_cache = torch.randn(num_pages, page_size, kv_heads, dim, dtype=torch.bfloat16, device=dev) * 0.1
    value_cache = torch.randn(num_pages, page_size, kv_heads, dim, dtype=torch.bfloat16, device=dev) * 0.1
    scale = dim**-0.5

    def check(width: int, heads: int, kv: int) -> None:
        keys = key_cache[:, :, :kv].contiguous()
        values = value_cache[:, :, :kv].contiguous()
        query = keys.new_empty(32 * width, heads, dim).normal_()
        table = torch.arange(16, dtype=torch.int32, device=dev).repeat(32, 1)
        lengths = (1981, 0, 1921, 892, 128, 512, 2048, 1155) * 4

        def inputs(count: int) -> tuple[PagedQsaRows, PagedAttentionMetadata]:
            meta = _qsa_prefill_metadata(keys, values, table[:count], (width,) * count, lengths[:count])
            meta.is_prefill, meta.is_graph = False, True
            meta.max_seq_len = 4096
            # Compare a dense-only graph to a mixed graph with masked sparse rows.
            limit = meta.max_seq_len if count == 1 else 2048
            batch = PagedQsaRows(slice(0, count * width), meta.block_table, meta.cu_seqlens, meta.kv_seq_lens, limit)
            return batch, meta

        # Use the original MATE C1 plan as the oracle, including main's
        # short single-split policy. Comparing to the new planner alone
        # would miss a uniform change to the single-request result.
        expected = []
        for index, length in enumerate(lengths):
            rows = query[index * width : (index + 1) * width]
            if not length:
                expected.append(torch.zeros_like(rows))
                continue
            lens = table.new_tensor([length])
            splits = int(length <= fa3_kernels.SINGLE_SPLIT_DECODE_MAX_LEN)
            if width == 1:
                plan = fa3_kernels.prepare_paged_decode_scheduler(rows, lens, length, kv, page_size, num_splits=splits)
                result = fa3_kernels.paged_decode_attention(rows, keys, values, lens, table[:1], scale, plan)
            else:
                offsets = table.new_tensor([0, width])
                plan = fa3_kernels.prepare_paged_prefill_scheduler(
                    rows, lens, offsets, width, length, kv, page_size, True, num_splits=splits
                )
                result = fa3_kernels.paged_prefill_attention(
                    rows, keys, values, lens, table[:1], offsets, width, scale, True, plan
                )
            expected.append(result)
        expected = torch.cat(expected)
        for count in (1, 2, 3, 4, 8, 16, 32):
            batch, meta = inputs(count)
            actual = qwen4_fa3.paged_decode(query[batch.rows], keys, values, batch, meta, scale)
            active = batch.lengths.repeat_interleave(width) > 0
            torch.testing.assert_close(actual[active], expected[: len(actual)][active], rtol=0, atol=0)

        batch, meta = inputs(4)
        lengths_before = batch.lengths.clone()
        batch.lengths.fill_(width)
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            replay = qwen4_fa3.paged_decode(query[batch.rows], keys, values, batch, meta, scale)
        batch.lengths.copy_(lengths_before)
        graph.replay()
        active = lengths_before.repeat_interleave(width) > 0
        torch.testing.assert_close(replay[active], expected[: len(replay)][active], rtol=0, atol=0)

    for geometry in ((1, 16, 2), (3, 16, 2), (4, 8, 1)):
        check(*geometry)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
@torch.no_grad()
def test_qwen4_tp2_projection_boundaries() -> None:
    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
    from xllm.python_v2.platforms.musa.ops.qwen4_projection import (
        Qwen4InputProjection,
        Qwen4OutputProjection,
        stable_projection,
    )

    torch.manual_seed(27)
    x = torch.randn(96, 2048, device="musa", dtype=torch.bfloat16)
    meta = _qsa_prefill_metadata(x, x, x.new_empty((1, 1), dtype=torch.int32), (4,), (128,))
    meta.is_prefill = False

    def prefill(projection: torch.nn.Module, inputs: torch.Tensor, widths: tuple[int, ...]) -> torch.Tensor:
        table = inputs.new_empty((len(widths), 20), dtype=torch.int32)
        lengths = tuple(2048 + width for width in widths)
        metadata = _qsa_prefill_metadata(inputs, inputs, table, widths, lengths)
        with set_forward_context(ForwardContext({PagedAttentionMetadata: metadata})):
            return projection(inputs)

    for projection in (
        Qwen4InputProjection(2048, 4608, 2, dtype=x.dtype, device=x.device),
        Qwen4InputProjection(2048, 6176, 2, dtype=x.dtype, device=x.device),
        Qwen4OutputProjection(2048, 2048, 2, reduce_results=False, dtype=x.dtype, device=x.device),
    ):
        projection.weight.normal_(std=0.01)
        with set_forward_context(ForwardContext({PagedAttentionMetadata: meta})):
            expected = torch.cat([projection(part) for part in x.split(4)])
            for rows in (1, 2, 31, 32, 33, 46, 47, 48, 63, 64, 65, 96):
                torch.testing.assert_close(projection(x[:rows]), expected[:rows], rtol=0, atol=0)
        for widths in ((34, 62), (32, 34, 65, 381)):
            inputs = x.new_empty((sum(widths), 2048)).normal_()
            expected = torch.cat([prefill(projection, part, (len(part),)) for part in inputs.split(widths)])
            torch.testing.assert_close(prefill(projection, inputs, widths), expected, rtol=0, atol=0)

    router = torch.nn.Linear(2048, 1288, bias=False, device=x.device, dtype=x.dtype)
    inputs = x.new_empty((129, 2048)).normal_()
    expected = torch.cat([router(part) for part in inputs.chunk(4)])
    torch.testing.assert_close(stable_projection(router, inputs, 64), expected, rtol=0, atol=0)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
@torch.no_grad()
def test_qsa_prefill_keeps_cold_and_cached_sequences_isolated() -> None:
    from xllm.python_v2.platforms.musa.execution_metadatas.qsa_metadata import QsaMetadata
    from xllm.python_v2.platforms.musa.ops.attention.qsa import hybrid_qsa_prefill

    pytest.importorskip("xllm_export")
    device = torch.device("musa:0")
    table = torch.arange(5, device=device, dtype=torch.int32)[:, None]
    keys = torch.zeros(5, 128, 2, 256, device=device, dtype=torch.bfloat16)
    values = torch.full_like(keys, 4)
    query = keys.new_zeros(33, 16, 256)
    expected = keys.new_tensor([1] * 9 + [2] * 7 + [4] * 5 + [8] * 12)
    packed_values = expected[:, None, None].expand(-1, 2, 256).contiguous()
    packed_values[16:21] = 0
    meta = _qsa_prefill_metadata(keys, values, table, (9, 0, 7, 5, 12), (9, 0, 7, 69, 12))
    index_cache = keys.new_zeros(5, 128, 1, 128)
    qsa = QsaMetadata({0: index_cache}, 4)
    for _ in range(2):
        actual = hybrid_qsa_prefill(
            query,
            torch.zeros_like(packed_values),
            packed_values,
            keys.new_zeros(33, 4, 128),
            index_cache,
            meta,
            0,
            plan=qsa.prepare_prefill(meta, 2048),
            scale=0.0625,
        )
        torch.testing.assert_close(actual, expected[:, None, None].expand_as(actual), rtol=0, atol=0)

    table = torch.arange(34, device=device, dtype=torch.int32).view(2, 17)
    keys = keys.new_zeros(34, 128, 1, 256)
    values = torch.ones_like(keys)
    values[17:].fill_(2)
    index_cache = keys.new_zeros(34, 128, 1, 128)
    meta = _qsa_prefill_metadata(keys, values, table, (34, 42), (2082, 2090))
    plan = QsaMetadata({0: index_cache}, 4).prepare_prefill(meta, 2048)
    assert len(plan.sparse) == 1
    query = keys.new_zeros(76, 8, 256)
    actual = hybrid_qsa_prefill(query, keys, values, keys.new_zeros(76, 4, 128), index_cache, meta, 0, plan, 0.0625)
    torch.testing.assert_close(actual[:34], torch.ones_like(actual[:34]), rtol=0, atol=0)
    torch.testing.assert_close(actual[34:], torch.full_like(actual[34:], 2), rtol=0, atol=0)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
@torch.no_grad()
def test_qsa_mixed_prefill_matches_single_request_layouts() -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
    from xllm.python_v2.platforms.musa.execution_metadatas.qsa_metadata import QsaMetadata, QsaPrefillPlan
    from xllm.python_v2.platforms.musa.ops.attention.fa3 import PagedFA3Kernel
    from xllm.python_v2.platforms.musa.ops.attention.qsa import Qwen4PagedFA3Kernel

    pytest.importorskip("xllm_export")
    device = torch.device("musa:0")
    keys = torch.randn(36, 128, 2, 256, device=device, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    layer = SimpleNamespace(layer_id=0, num_heads=16, num_kv_heads=2, head_dim=256, causal=True, scale=0.0625)
    pages = torch.arange(36, device=device, dtype=torch.int32).reshape(4, 9)
    for widths in ((2, 128), (128, 128), (128, 512), (375, 34, 42), (381, 441, 8, 9)):
        table = pages[: len(widths)]
        query = keys.new_empty(sum(widths), 16, 256).normal_()
        lengths = (1026, 512) if widths == (128, 512) else (1026, 640, 554, 521)[: len(widths)]
        meta = _qsa_prefill_metadata(keys, values, table, widths, lengths)
        expected = []
        for request, width in enumerate(meta.query_lengths):
            length = meta.kv_lengths[request]
            start = sum(widths[:request])
            rows = slice(start, start + width)
            single = _qsa_prefill_metadata(keys, values, table[request : request + 1], (width,), (length,))
            with set_forward_context(ForwardContext({PagedAttentionMetadata: single})):
                key = value = None
                if length == width:
                    key, value = (cache[table[request].long()].flatten(0, 1)[:width] for cache in (keys, values))
                expected.append(PagedFA3Kernel().execute(query[rows], key, value, layer, kv_cache_written=True))

        qsa = QsaMetadata({}, 4)
        assert meta.cached_query_widths == widths
        assert replace(meta, kv_lengths=meta.query_lengths).cached_query_widths is None
        plan = qsa.prepare_prefill(meta, None)
        assert not plan.sparse and qsa.prepare_prefill(meta, 1024).sparse
        context = ForwardContext({PagedAttentionMetadata: meta, QsaMetadata: qsa, QsaPrefillPlan: plan})
        with set_forward_context(context):
            for _ in range(2):
                actual = Qwen4PagedFA3Kernel().execute(query, None, None, layer, kv_cache_written=True)
                torch.testing.assert_close(actual, torch.cat(expected), rtol=0, atol=0)
        assert len(qsa.prepare_prefill(single, None).paged) == 1
        assert len(plan.paged) == len(widths)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
@torch.inference_mode()
def test_qwen4_qsa_group_uses_first_mrope_position() -> None:
    from xllm.python_v2.platforms.musa.execution_metadatas.qsa_metadata import QsaMetadata
    from xllm.python_v2.platforms.musa.models.qwen4 import Qwen4Config
    from xllm.python_v2.platforms.musa.ops.attention.qsa import QsaIndexer
    from xllm.python_v2.platforms.musa.ops.rotary import PartialRotaryEmbedding

    device = torch.device("musa", 0)
    rotary = PartialRotaryEmbedding(
        128, 64, 4096, 10000000.0, torch.bfloat16, device, mrope_section=(11, 11, 10), mrope_interleaved=True
    )
    cache = torch.zeros(3, 8, 1, 128, device=device, dtype=torch.bfloat16)
    state = torch.zeros(6, 3, dtype=torch.int32, device=device)
    weight = torch.zeros(128, device=device, dtype=torch.bfloat16)
    # The first request straddles two chunks. The second starts in another
    # page and has a different visual grid. Keep the graph's padded stride.
    positions = torch.tensor(
        [[7, 7, 7, 7, 23, 23, 23, 23, 0], [8, 8, 8, 8, 24, 24, 24, 24, 0], [9, 10, 11, 12, 25, 26, 27, 28, 0]],
        dtype=torch.int32,
        device=device,
    )

    def store(slots: list[int], lengths: list[int], boundaries: list[int], pos: torch.Tensor) -> None:
        ids = torch.tensor(slots, dtype=torch.int32, device=device)
        raw = cache.new_ones((len(slots), 128))
        mrope = pos.ndim == 2
        torch.ops.xllm_ops.qwen4_store_qsa_keys(
            cache,
            raw,
            ids,
            ids.new_tensor(lengths),
            ids.new_tensor(boundaries),
            weight,
            rotary.cos_sin_cache,
            1e-6,
            False,
            pos,
            rotary._mrope_axes if mrope else None,
            state if mrope else None,
        )

    store([16, 17], [34], [0, 2], positions[:, :2])
    store([18, 19, 0, 1, 2, 3], [36, 68], [0, 2, 6], positions[:, 2:8])
    expected = rotary(positions[:, [0, 4]], cache.new_ones((2, 1, 128)))
    torch.testing.assert_close(cache.view(-1, 1, 128)[[19, 3]], expected, atol=0, rtol=0)

    # A group of generated text follows an image, so its KV length is
    # larger than its rotary position. Verify only the last token arrives.
    cache[0, 4:7].fill_(1)
    store([7], [72], [0, 1], positions.new_tensor([34]))
    expected = rotary(positions.new_tensor([31]), cache.new_ones((1, 1, 128)))
    torch.testing.assert_close(cache[0, 7:8], expected, atol=0, rtol=0)

    cfg = Qwen4Config(128, 1, 1, 1, 256, 128, 32, ("full_attention",))
    indexer = QsaIndexer(cfg, 0, cache.dtype, device, rotary)
    indexer.index_qk_proj.weight.fill_(1 / cfg.hidden_size)
    indexer.k_layernorm.weight.zero_()
    qsa = QsaMetadata({0: cache}, 4, group_positions=state)
    visual = positions.new_tensor([[2050, 2050, 2066, 2067], [2065, 2065, 2066, 2067], [2064, 2065, 2066, 2067]])
    prefix = 2050 + 16 * 16 - 2
    table = positions.new_full((1, prefix // cache.size(1) + 1), -1)
    table[0, -1] = 1

    def update(start: int, end: int, prefill: bool) -> None:
        width = end - start
        meta = _qsa_prefill_metadata(cache, cache, table, (width,), (prefix + end,))
        meta.is_prefill = prefill
        meta.slot_mapping = torch.arange(8 + start, 8 + end, dtype=torch.int32, device=device)
        indexer.update_cache(cache.new_ones((width, cfg.hidden_size)), meta, qsa, visual[:, start:end])

    update(0, 4, True)
    full = cache[1, 3:4].clone()
    expected = rotary(visual[:, :1], cache.new_ones((1, 1, 128)))
    torch.testing.assert_close(full, expected, atol=0, rtol=0)
    cache[1].zero_()
    state.zero_()
    update(0, 3, True)
    update(3, 4, False)
    torch.testing.assert_close(cache[1, 3:4], full, atol=0, rtol=0)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_qwen4_qsa_grouped_tail_matches_individual_rows() -> None:
    device = torch.device("musa", 0)
    select_slots = torch.ops.xllm_ops.qwen4_qsa_select_slots
    cache = torch.randn(40, 128, 1, 128, device=device, dtype=torch.bfloat16)
    queries = torch.randn(35, 4, 128, device=device, dtype=torch.bfloat16)
    lengths = torch.arange(3000, 3035, device=device, dtype=torch.int32)
    lengths[::5] = 0
    complete = lengths // 4
    shared = torch.arange(24, device=device, dtype=torch.int32)
    for rows in (33, 34, 35):
        table = shared.expand(rows, -1)
        if rows == 34:
            table = table.clone()
            table[1::2] = shared.flip(0)
            table[::3, -1] = -1
        actual = select_slots.strided(queries[:rows], cache, table, lengths[:rows], complete[:rows])
        expected = torch.cat(
            [
                select_slots(queries[part], cache, table[part].clone(), lengths[part], complete[part])
                for part in (slice(0, 17), slice(17, rows))
            ]
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Reordering physical pages and adding later drafts must not change
    # the order of the first query's reduction or expose masked KV rows.
    from xllm.python_v2.platforms.musa.ops.tilelang.qsa_decode import qsa_sparse_decode_grouped

    keys = torch.randn(5120, 1, 256, device=device, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    query = torch.randn(8, 8, 256, device=device, dtype=torch.bfloat16)
    gate = torch.randn_like(query)
    union = torch.ops.xllm_ops.qwen4_qsa_build_group_union
    select_decode = torch.ops.xllm_ops.qwen4_qsa_select_decode
    for width in (3, 4):
        slots = actual[1 : 1 + 2 * width].clone()
        n = len(slots)
        out = qsa_sparse_decode_grouped(query[:n], keys, values, union(slots, width), gate[:n], width)
        assert out.isfinite().all() and not out[4].count_nonzero()
        slots[1:width] = -1
        remapped = torch.where(slots >= 0, slots ^ 128, slots)
        pages = torch.arange(len(keys), device=device) ^ 128
        other = qsa_sparse_decode_grouped(
            query[:width], keys[pages], values[pages], union(remapped[:width], width), gate[:width], width
        )
        torch.testing.assert_close(out[0], other[0], rtol=0, atol=0)
        assert not other[1:].count_nonzero()

        table = torch.randperm(40, device=device, dtype=torch.int32).expand(n, -1)
        probes = queries[:n].clone()
        probes[-1] = probes[0]
        query[n - 1] = query[0]
        gate[n - 1] = gate[0]
        for target in (2136 + width % 4, 4084, 4760):
            starts = torch.tensor([target, target + 1 - width], device=device, dtype=torch.int32)
            lengths = (starts[:, None] + torch.arange(width, device=device, dtype=torch.int32)).flatten()
            layout = select_decode(probes, cache, table, lengths, lengths // 4, width)
            shifted = qsa_sparse_decode_grouped(query[:n], keys, values, layout, gate[:n], width)
            torch.testing.assert_close(shifted[0], shifted[-1], rtol=0, atol=0)
            tail = target % 4
            if tail:
                logical = torch.arange(target - tail, target, device=device)
                physical = table[0, logical // 128] * 128 + logical % 128
                tail_values = torch.zeros_like(values)
                tail_values[physical] = 2048
                zeros = torch.zeros_like(query[:n])
                result = qsa_sparse_decode_grouped(zeros, torch.zeros_like(keys), tail_values, layout, zeros, width)
                expected = 0.5 * 2048 * tail / (2048 + tail)
                torch.testing.assert_close(result[0], torch.full_like(result[0], expected), rtol=0, atol=0)
            layout = select_decode(probes, cache, table, lengths, lengths // 4, 1)
            single = qsa_sparse_decode_grouped(query[:n], keys, values, layout, gate[:n], 1)
            torch.testing.assert_close(shifted, single, rtol=0, atol=0)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
@pytest.mark.parametrize("hidden_size", [256, 512])
def test_qwen4_fp8_moe_ragged_expert_tiles(hidden_size: int) -> None:
    from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import (
        fp8_moe_ragged,
        fp8_moe_sqmma,
        quantize_swiglu_fp8,
        supports_moe_sqmma,
        use_moe_sqmma,
    )

    assert supports_moe_sqmma(256, 2048, 512)
    assert not supports_moe_sqmma(256, 4096, 1024)
    assert not use_moe_sqmma(4096, 256, 2048, 256)
    assert use_moe_sqmma(1536, 256, 2048, 256)
    assert not use_moe_sqmma(1544, 256, 2048, 256)
    device = torch.device("musa", 0)
    torch.manual_seed(17)
    for assignments in (2048, 2049):
        ids = torch.randint(-1, 256, (assignments, 1), dtype=torch.int32)
        expected = torch.bincount(ids.flatten() + 1, minlength=257)[1:].cumsum(0, dtype=torch.int32)
        hidden = torch.zeros(assignments, 256, dtype=torch.bfloat16, device=device)
        ends = torch.ops.xllm_ops.fused_moe_preprocess_fp8_sqmma(hidden, ids.to(device), 256)[3]
        torch.testing.assert_close(ends.cpu(), expected)
    boundary = [0, 15, 16, 0, 17, 0, 0, 0]

    def quantized(*shape: int) -> tuple[torch.Tensor, torch.Tensor]:
        values = torch.randn(*shape, device=device).to(torch.float8_e4m3fn)
        scale_shape = (shape[0], *(width // 128 for width in shape[1:]))
        return values, torch.rand(*scale_shape, device=device) * 0.25 + 0.01

    def reference(
        inputs: tuple[torch.Tensor, torch.Tensor], weights: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        rows = inputs[0].cpu().double() * inputs[1].cpu().double().repeat_interleave(128, 1)
        scales = weights[1].cpu().double().repeat_interleave(128, 1).repeat_interleave(128, 2)
        experts = weights[0].cpu().double() * scales
        return torch.cat([part @ weight.T for part, weight in zip(rows.split(counts), experts, strict=True)])

    compact = quantized(sum(boundary), hidden_size)
    gate_up = quantized(len(boundary), 512, hidden_size)
    down = quantized(len(boundary), hidden_size, 256)
    expanded = boundary.copy()
    expanded[4] += 1
    for counts in ([0] * len(boundary), boundary, expanded):
        assignments = sum(counts)
        inputs = tuple(torch.cat((part, part[-1:]))[:assignments] for part in compact)
        packed = torch.full((assignments, 512), torch.nan, device=device, dtype=torch.bfloat16)
        result = packed.new_full((assignments, hidden_size), torch.nan)
        ids = torch.arange(len(counts), dtype=torch.int32).repeat_interleave(torch.tensor(counts))
        ids = ids.to(device).reshape(-1, 1)
        hidden = packed.new_zeros((assignments, hidden_size))
        if use_moe_sqmma(assignments, *down[0].shape):
            preprocess = torch.ops.xllm_ops.fused_moe_preprocess_fp8_sqmma
            project = fp8_moe_sqmma
            expected_routing = torch.tensor(counts).cumsum(0, dtype=torch.int32)
        else:
            preprocess = torch.ops.xllm_ops.fused_moe_preprocess_fp8
            project = fp8_moe_ragged
            expected_routing = torch.tensor(counts, dtype=torch.int32)
        routing = preprocess(hidden, ids, len(counts))[3]
        torch.testing.assert_close(routing.cpu(), expected_routing)
        project(inputs, gate_up, down, routing, packed, result)
        if not assignments:
            fp8_moe_ragged(inputs, gate_up, down, routing, packed, result)
            continue
        torch.testing.assert_close(packed.cpu().double(), reference(inputs, gate_up), rtol=0.005, atol=1e-5)
        torch.testing.assert_close(
            result.cpu().double(), reference(quantize_swiglu_fp8(packed), down), rtol=0.005, atol=1e-5
        )
        if counts == boundary:
            graph = torch.musa.MUSAGraph()
            with torch.musa.graph(graph):
                boundaries = preprocess(hidden, ids, len(counts))[3]
                project(inputs, gate_up, down, boundaries, packed, result)
            expected = result.clone()
            ids[-1] = -1
            packed.fill_(torch.nan)
            result.fill_(torch.nan)
            graph.replay()
            torch.testing.assert_close(result[:-1], expected[:-1], rtol=0, atol=0)
            assert packed[-1].isnan().all() and result[-1].isnan().all()


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_gdn_state_indices_follow_graph_replay() -> None:
    from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadata

    read = torch.tensor([1, 2, 3], device="musa", dtype=torch.int32)
    write = read.clone()
    initial = read > 0
    metadata = GdnMetadata({}, read, write, initial, read.new_tensor([0, 1, 2, 3]), False)
    warmup = metadata.state_indices(4)
    assert metadata.state_indices(4) is warmup
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        metadata.reset_step()
        indices = metadata.state_indices(4)
        direct = metadata.state_indices(1)
        conv_slots, accepted = direct.single_step_conv
    read.copy_(read.new_tensor([2, 0, 1]))
    write.copy_(write.new_tensor([3, 1, -1]))
    initial[2] = False
    graph.replay()
    assert indices.conv_slots.tolist() == direct.ssm_slots.tolist() == [3, 1, -1]
    assert conv_slots.tolist() == [3, 1, -1] and accepted.tolist() == [1, 1, 1]
    assert indices.ssm_read.tolist() == [8, 0, 4]
    assert indices.ssm_write.tolist() == [12, 4, -4]
    assert indices.ssm_slots.tolist() == [12, 4, -1]
    assert indices.valid.tolist() == [True, False, False]


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_qwen4_gdn_verify_preserves_small_decay_and_slot_ownership() -> None:
    from xllm.python_v2.platforms.musa.ops.tilelang.gdn_verify_direct import try_verify_in_place

    device = torch.device("musa", 0)
    activations = (-18.0, -16.0, -15.5625, -15.0)
    qkv = torch.zeros(2, 4, 768, dtype=torch.bfloat16, device=device)
    gate_a = qkv.new_empty((8, 6))[:, :4]
    gate_a.copy_(qkv.new_tensor(activations))
    gate_b = qkv.new_zeros(8, 4)
    log_decay = torch.full((4,), 15.0, device=device)
    bias = torch.zeros_like(log_decay)
    state = torch.ones(16, 4, 128, 128, device=device)
    reads = torch.tensor([6, 12], device=device, dtype=torch.int32)
    writes = torch.tensor([1, 2], device=device, dtype=torch.int32)

    def run(pool: torch.Tensor) -> torch.Tensor | None:
        return try_verify_in_place(qkv, gate_a, gate_b, log_decay, bias, pool, reads, writes, 1, 128**-0.5)

    assert run(state[:-1]) is None
    output = run(state)
    assert output is not None and output.count_nonzero() == 0
    decay = [math.exp(-math.exp(15.0) * math.log1p(math.exp(value))) for value in activations]
    expected = torch.ones_like(state)
    for step in range(4):
        expected[4 + step].copy_(state.new_tensor([rate ** (step + 1) for rate in decay])[:, None, None])
    torch.testing.assert_close(state, expected, rtol=1e-6, atol=0)

    qkv.normal_()
    gate_a.normal_()
    gate_b.normal_()
    log_decay.zero_()
    state.normal_()
    reads = reads.new_tensor([6, 11])
    pool = state.index_select(0, reads.new_tensor([0, 6, 11]))
    serial = state.clone()
    tiled = state.clone()
    verify = torch.ops.xllm_ops.qwen4_gdn_spec_verify
    outputs = []
    for request in range(2):
        group = slice(request, request + 1)
        tokens = slice(request * 4, (request + 1) * 4)
        outputs.append(
            verify(
                qkv[group],
                gate_a[tokens],
                gate_b[tokens],
                log_decay,
                bias,
                serial,
                reads[group],
                writes[group],
                None,
                1,
                128**-0.5,
            )
        )
    actual = verify(qkv, gate_a, gate_b, log_decay, bias, state, reads, writes, None, 1, 128**-0.5)
    torch.testing.assert_close(actual, torch.cat(outputs), rtol=0, atol=0)
    torch.testing.assert_close(state, serial, rtol=0, atol=0)
    torch.testing.assert_close(run(tiled), actual, rtol=0, atol=0)
    torch.testing.assert_close(tiled, serial, rtol=0, atol=0)
    for step in range(4):
        decoded = verify(
            qkv[:, step : step + 1],
            gate_a[step::4],
            gate_b[step::4],
            log_decay,
            bias,
            pool,
            writes,
            writes,
            None,
            1,
            128**-0.5,
        )
        torch.testing.assert_close(decoded, actual[step::4], rtol=0, atol=0)
        torch.testing.assert_close(pool[1:], serial[4 + step : 12 : 4], rtol=0, atol=0)
    invalid = verify(qkv, gate_a, gate_b, log_decay, bias, state, reads.flip(0), writes, None, 1, 128**-0.5)
    assert invalid.count_nonzero() == 0
    torch.testing.assert_close(state, serial, rtol=0, atol=0)

    slots = torch.arange(1, 258, device=device, dtype=torch.int32)
    accepted = torch.full_like(slots, 3)
    owners = slots.new_full((258,), -1)
    checkpoints = torch.empty_like(owners)
    initial = torch.empty_like(owners, dtype=torch.bool)
    conv_slots = torch.empty_like(owners, dtype=torch.int64)
    conv_accepted = torch.empty_like(conv_slots)
    torch.ops.xllm_ops.gdn_update_verify_metadata(
        slots, slots, accepted, 4, owners, owners, initial, checkpoints, conv_slots, conv_accepted
    )
    assert owners[-2:].tolist() == [257, 0]
    assert initial[-2:].tolist() == [True, False]
    assert checkpoints[-2:].tolist() == [1030, -1]
    assert conv_slots[-2:].tolist() == [257, -1]
    assert conv_accepted[-2:].tolist() == [3, 1]

    read, write, conv_i32 = (torch.empty_like(owners[:4]) for _ in range(3))
    sources, targets = slots.new_tensor([0, 2, -1]), slots.new_tensor([3, 1, -1])
    outputs = (read, write, initial[:4], checkpoints[:4], conv_slots[:4], conv_accepted[:4], conv_i32)
    torch.ops.xllm_ops.gdn_update_verify_metadata(sources, targets, accepted[:3], 4, *outputs)
    assert read.tolist() == [0, 2, -1, 0] and write.tolist() == [3, 1, -1, 0]
    assert initial[:4].tolist() == [False, True, False, False]
    assert checkpoints[:4].tolist() == [0, 10, -1, -1]
    assert conv_slots[:4].tolist() == conv_i32.tolist() == [3, 1, -1, -1]
    history = qkv.new_ones(2, 32, 6)
    verified = torch.ops.xllm_ops.causal_conv1d_spec_verify(
        qkv.new_ones(2, 32, 4), qkv.new_ones(32, 4), history, slots.new_tensor([-1, 1]), slots.new_tensor([0, 4])
    )
    assert verified[0].count_nonzero() == 0 and verified[1].gt(0).all() and history[0].eq(1).all()


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_skinny_gemms_and_conv_verify_proj() -> None:
    from dataclasses import replace

    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
    from xllm.python_v2.platforms.musa.models.qwen4 import Qwen4Config
    from xllm.python_v2.platforms.musa.ops.hyper_connection import HyperConnection

    dev = torch.device("musa", 0)
    normed = torch.arange(3 * 4 * 2048, device=dev).view(3, 4, 2048).sin().bfloat16()
    gate = normed.roll(7, dims=2)
    mixed = torch.ops.xllm_ops.qwen4_hc_gate_mix(normed.flatten(1), gate.flatten(1), 4)
    expected = (normed.cpu().double() * gate.cpu().double().sigmoid()).mean(1)
    torch.testing.assert_close(mixed.cpu().double(), expected, rtol=0.005, atol=1e-6)
    padded = [torch.nn.functional.pad(part, (0, 8)).flatten(1) for part in (normed, gate)]
    generic = torch.ops.xllm_ops.qwen4_hc_gate_mix(*padded, 4)
    torch.testing.assert_close(mixed, generic[:, :2048], rtol=0, atol=0)

    generator = torch.Generator().manual_seed(417)
    lowrank = torch.randint(-8, 9, (9, 256), generator=generator).float() / 8
    for channels in (4, 2):
        up = torch.randint(-8, 9, (channels * 256, 256), generator=generator).float() / 32
        values = torch.randn(9, channels, 256, generator=generator).bfloat16()
        gates = (lowrank @ up.T).bfloat16().view_as(values).double().sigmoid()
        reference = (values.double() * gates).mean(1)
        inputs = lowrank.to(dev, torch.bfloat16)
        weights = up.to(dev, torch.bfloat16)
        norm_values = values.flatten(1).to(dev)
        full = torch.ops.xllm_ops.qwen4_hc_up_gate_mix(inputs, weights, norm_values, channels)
        torch.testing.assert_close(full.cpu().double(), reference, rtol=0.004, atol=1e-6)
        for rows in range(1, 9):
            result = torch.ops.xllm_ops.qwen4_hc_up_gate_mix(inputs[:rows], weights, norm_values[:rows], channels)
            torch.testing.assert_close(result, full[:rows], rtol=0, atol=0)

    with torch.no_grad():
        config = Qwen4Config(2048, 1, 16, 2, 256, 512, 32, ("full_attention",), tp_size=2, fp8=True)
        hc = HyperConnection(config, torch.bfloat16, dev)
        for param in hc.parameters():
            param.normal_(std=0.01)
        streams = normed.repeat(2, 1, 1)
        assert hc(streams)[0].isfinite().all()
        expected = torch.cat([hc(part, is_decode=True)[0] for part in streams.chunk(2)])
        torch.testing.assert_close(hc(streams, is_decode=True)[0], expected, rtol=0, atol=0)
        for sequences, fp8 in ((8, True), (16, True), (32, True), (16, False)):
            streams = normed.new_empty(sequences * 4, 4, 2048).normal_()
            decode_config = replace(config, max_seqs_per_batch=sequences, fp8=fp8)
            decode = HyperConnection(decode_config, torch.bfloat16, dev)
            verify = HyperConnection(replace(decode_config, num_speculative_tokens=3), torch.bfloat16, dev)
            decode.load_state_dict(hc.state_dict())
            verify.load_state_dict(hc.state_dict())
            expected = torch.cat([decode(part, is_decode=True)[0] for part in streams[:6].chunk(2)])
            torch.testing.assert_close(verify(streams[:6], is_decode=True)[0], expected, rtol=0, atol=0)
            parts = [decode(part, is_decode=True) for part in streams.split(4)]
            for rows in (8, 9, 12, 16, 31, 32, len(streams)):
                output, inject = verify(streams[:rows], is_decode=True)
                torch.testing.assert_close(output, torch.cat([p[0] for p in parts])[:rows], rtol=0, atol=0)
                torch.testing.assert_close(inject, torch.cat([p[1] for p in parts])[:rows], rtol=0, atol=0)
            combined = verify.combine(streams, *verify(streams, is_decode=True), is_decode=True)
            chunks = zip(streams.split(4), parts, strict=True)
            expected = torch.cat([decode.combine(part, *values, is_decode=True) for part, values in chunks])
            torch.testing.assert_close(combined, expected, rtol=0, atol=0)
        for widths, lengths in (
            ((512, 512), (512, 512)),
            ((411, 506), (1947, 2042)),
            ((441, 8), (1977, 2056)),
            ((375, 34, 42), (1911, 2082, 2090)),
            ((381, 441, 8, 9), (1917, 1977, 2056, 2057)),
        ):
            streams = normed.new_empty(sum(widths), 4, 2048).normal_()
            slots = torch.arange(sum(widths), device=dev, dtype=torch.int32)
            meta = PagedAttentionMetadata(
                {},
                slots,
                None,
                slots.new_tensor(lengths),
                slots.new_tensor(tuple(itertools.accumulate(widths, initial=0))),
                widths,
                lengths,
                max(widths),
                max(lengths),
                True,
            )
            expected = torch.cat([hc(part)[0] for part in streams.split(widths)])
            with set_forward_context(ForwardContext({PagedAttentionMetadata: meta})):
                torch.testing.assert_close(hc(streams)[0], expected, rtol=0, atol=0)

    torch.manual_seed(4)
    # BF16 skinny GEMM
    x = torch.randn(4, 5120, dtype=torch.bfloat16, device=dev) * 0.1
    w = torch.randn(48, 5120, dtype=torch.bfloat16, device=dev) * 0.1
    out = torch.empty(4, 48, dtype=torch.bfloat16, device=dev)
    torch.ops.xllm_ops.skinny_bf16_gemm(x, w, out)
    torch.testing.assert_close(out, torch.nn.functional.linear(x, w), rtol=1e-2, atol=2e-2)

    # FP8 skinny GEMM (N >= 65536)
    a = (torch.randn(2, 5120, dtype=torch.bfloat16, device=dev) * 0.1).to(torch.float8_e4m3fn)
    b = (torch.randn(65536, 5120, dtype=torch.bfloat16, device=dev) * 0.1).to(torch.float8_e4m3fn)
    a_s = torch.ones(2, 40, dtype=torch.float32, device=dev)
    b_s = torch.ones(512, 40, dtype=torch.float32, device=dev)
    out_fp8 = torch.empty(2, 65536, dtype=torch.bfloat16, device=dev)
    torch.ops.xllm_ops.fp8_skinny_gemm(a, b, a_s, b_s, out_fp8)
    from mate.deep_gemm import fp8_gemm_nt

    ref_fp8 = torch.empty_like(out_fp8)
    fp8_gemm_nt((a, a_s), (b, b_s), ref_fp8, backend="mudnn")
    assert (
        torch.nn.functional.cosine_similarity(out_fp8.float().flatten(), ref_fp8.float().flatten(), dim=0).item()
        > 0.9999
    )

    # causal_conv1d_mtp_verify_with_projection
    bs, conv_dim, w_len = 2, 5120, 4
    inp = torch.randn(bs, w_len, conv_dim, dtype=torch.bfloat16, device=dev) * 0.2
    cw = torch.randn(conv_dim, 4, dtype=torch.bfloat16, device=dev) * 0.2
    st_ref = torch.randn(8, w_len + 2, conv_dim, dtype=torch.bfloat16, device=dev) * 0.2
    st_fused = st_ref.clone()
    idx64 = torch.tensor([1, 3], dtype=torch.int64, device=dev)
    acc64 = torch.tensor([3, 4], dtype=torch.int64, device=dev)
    out_ref = torch.ops.xllm_ops.causal_conv1d_spec_verify(
        inp.transpose(1, 2), cw, st_ref.transpose(1, 2), idx64, acc64
    ).transpose(1, 2)
    h = torch.randn(bs * w_len, 5120, dtype=torch.bfloat16, device=dev) * 0.1
    out_c = torch.empty_like(inp)
    out_ba = torch.empty(bs * w_len, 48, dtype=torch.bfloat16, device=dev)
    torch.ops.xllm_ops.causal_conv1d_mtp_verify_with_projection(
        inp.transpose(1, 2),
        cw,
        st_fused.transpose(1, 2),
        idx64.to(torch.int32),
        acc64,
        out_c.transpose(1, 2),
        h,
        w,
        out_ba,
    )
    torch.testing.assert_close(out_c, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(st_fused, st_ref, rtol=0, atol=0)
    torch.testing.assert_close(out_ba, torch.nn.functional.linear(h, w), rtol=1e-2, atol=2e-2)


def _tp2_worker(rank: int, world_size: int, port: int) -> None:
    import torch_musa  # noqa: F401
    import xllm_export  # noqa: F401

    from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
    from xllm.python_v2.platforms.musa.ops.distributed.all_reduce_norm import (
        get_tp_all_reduce_norm,
        prepare_tp_norm_inputs,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.musa.set_device(rank)
    device = torch.device("musa", rank)
    dist.init_process_group(backend="mccl", rank=rank, world_size=world_size)
    distributed.register_group("tp", dist.group.WORLD, device=device)
    try:
        comm = get_tp_all_reduce_norm(device, hidden=5120, tp_size=world_size, max_rows=264)
        assert comm is not None
        assert len(comm._staging_slots) == 2

        torch.manual_seed(100 + rank)
        rows = 4
        x0 = torch.randn(rows, 5120, dtype=torch.bfloat16, device=device) * 0.1
        x1 = torch.randn(rows, 5120, dtype=torch.bfloat16, device=device) * 0.1
        res = torch.randn(rows, 5120, dtype=torch.bfloat16, device=device) * 0.1
        w = torch.randn(5120, dtype=torch.bfloat16, device=device) * 0.1

        # Eager ping-pong across intermediate skip_end_barrier=True and closeout skip_end_barrier=False
        buf0 = comm.projection_output(rows)
        assert buf0 is not None
        buf0.copy_(x0)
        oq0, os0, r1, h0 = comm.forward_quantized(buf0, res, w, 1e-6, keep_hidden=True, skip_end_barrier=True)
        assert oq0.shape == (rows, 5120) and oq0.dtype == torch.float8_e4m3fn
        assert os0.shape == (rows, 40) and os0.dtype == torch.float32
        assert h0 is not None and h0.shape == (rows, 5120)

        buf1 = comm.projection_output(rows)
        assert buf1 is not None and buf1.data_ptr() != buf0.data_ptr()
        buf1.copy_(x1)
        out1, r2 = comm.forward(buf1, r1, w, 1e-6, skip_end_barrier=False)
        assert out1.shape == (rows, 5120) and r2.shape == (rows, 5120)

        # Reference check via dist.all_reduce
        sum0 = x0.clone()
        dist.all_reduce(sum0, group=dist.group.WORLD)
        res_ref = (sum0.float() + res.float()).to(torch.bfloat16)
        torch.testing.assert_close(r1, res_ref, rtol=1e-2, atol=2e-2)

        # MUSA Graph capture & replay using prepare_tp_norm_inputs
        stream = torch.musa.Stream(device=device)
        gx0 = torch.randn(rows, 5120, dtype=torch.bfloat16, device=device) * 0.1
        gx1 = torch.randn(rows, 5120, dtype=torch.bfloat16, device=device) * 0.1
        gres = torch.randn(rows, 5120, dtype=torch.bfloat16, device=device) * 0.1

        def run_step():
            q, s, r_mid, hb = comm.forward_quantized(gx0, gres, w, 1e-6, keep_hidden=True, skip_end_barrier=True)
            bf, r_end = comm.forward(gx1, r_mid, w, 1e-6, skip_end_barrier=False)
            return q, s, hb, bf, r_end

        stream.wait_stream(torch.musa.current_stream(device))
        with torch.musa.stream(stream):
            with prepare_tp_norm_inputs() as registration:
                run_step()
            graph = torch.musa.MUSAGraph()
            with registration.capture(), torch.musa.graph(graph, stream=stream):
                gq, gs, ghb, gbf, grend = run_step()
            registration.bind()
            gx0.mul_(1.5)
            gx1.mul_(0.5)
            graph.replay()
        stream.synchronize()
        eq, es, _, eb, er = run_step()
        torch.testing.assert_close(gbf, eb, rtol=0, atol=0)
        torch.testing.assert_close(grend, er, rtol=0, atol=0)
        torch.testing.assert_close(gq.float(), eq.float(), rtol=0, atol=0)
        torch.testing.assert_close(gs, es, rtol=0, atol=0)

        # TP2 ping-pong direct-write inside MUSA graph capture + reuse_scratch=True
        def run_pingpong_step(*, reuse_scratch: bool = True):
            p0 = comm.projection_output(rows)
            assert p0 is not None
            p0.copy_(gx0)
            q, s, r_mid, hb = comm.forward_quantized(
                p0, gres, w, 1e-6, keep_hidden=True, skip_end_barrier=True, reuse_scratch=reuse_scratch
            )
            if reuse_scratch:
                assert q.data_ptr() == comm._norm_q_scratch[:rows].data_ptr()
                assert s.data_ptr() == comm._norm_s_scratch[:rows].data_ptr()
                assert r_mid.data_ptr() == comm._residual_scratch[:rows].data_ptr()
                assert hb is not None and hb.data_ptr() == comm._norm_bf16_scratch[:rows].data_ptr()
            p1 = comm.projection_output(rows)
            assert p1 is not None and p1.data_ptr() != p0.data_ptr()
            p1.copy_(gx1)
            bf, r_end = comm.forward(p1, r_mid, w, 1e-6, skip_end_barrier=False)
            return q, s, hb, bf, r_end

        stream.wait_stream(torch.musa.current_stream(device))
        with torch.musa.stream(stream):
            with prepare_tp_norm_inputs() as registration:
                run_pingpong_step(reuse_scratch=True)
            pp_graph = torch.musa.MUSAGraph()
            with registration.capture(), torch.musa.graph(pp_graph, stream=stream):
                pq, ps, phb, pbf, prend = run_pingpong_step(reuse_scratch=True)
            registration.bind()
            gx0.mul_(1.25)
            gx1.mul_(0.75)
            pp_graph.replay()
            # Second consecutive replay without manual reset_staging_slot().
            gx0.mul_(0.8)
            gx1.mul_(1.2)
            pp_graph.replay()
        stream.synchronize()
        # Snapshot replay views before eager reference runs on the same communicator.
        pq_snap = pq.clone()
        ps_snap = ps.clone()
        phb_snap = phb.clone()
        pbf_snap = pbf.clone()
        prend_snap = prend.clone()
        comm.reset_staging_slot()
        epq, eps, ephb, epbf, eprend = run_pingpong_step(reuse_scratch=False)
        torch.testing.assert_close(pbf_snap, epbf, rtol=0, atol=0)
        torch.testing.assert_close(prend_snap, eprend, rtol=0, atol=0)
        torch.testing.assert_close(pq_snap.float(), epq.float(), rtol=0, atol=0)
        torch.testing.assert_close(ps_snap, eps, rtol=0, atol=0)
        torch.testing.assert_close(phb_snap, ephb, rtol=0, atol=0)

        # Consecutive forward_quantized calls where r1 aliases residual_out of call 2 (Decoder pattern).
        def run_consecutive_quant_step(*, reuse_scratch: bool = True):
            p0 = comm.projection_output(rows)
            assert p0 is not None
            p0.copy_(gx0)
            q0, s0, r1, h0 = comm.forward_quantized(
                p0, gres, w, 1e-6, keep_hidden=True, skip_end_barrier=True, reuse_scratch=reuse_scratch
            )
            q0_out, s0_out, h0_out = q0.clone(), s0.clone(), h0.clone()
            p1 = comm.projection_output(rows)
            assert p1 is not None and p1.data_ptr() != p0.data_ptr()
            p1.copy_(gx1)
            q1, s1, r2, _ = comm.forward_quantized(
                p1, r1, w, 1e-6, keep_hidden=False, skip_end_barrier=False, reuse_scratch=reuse_scratch
            )
            if reuse_scratch:
                assert r1.data_ptr() == comm._residual_scratch[:rows].data_ptr()
                assert r2.data_ptr() == r1.data_ptr()
            return q0_out, s0_out, h0_out, q1, s1, r2

        stream.wait_stream(torch.musa.current_stream(device))
        with torch.musa.stream(stream):
            with prepare_tp_norm_inputs() as registration:
                run_consecutive_quant_step(reuse_scratch=True)
            cq_graph = torch.musa.MUSAGraph()
            with registration.capture(), torch.musa.graph(cq_graph, stream=stream):
                cq0, cs0, ch0, cq1, cs1, cr2 = run_consecutive_quant_step(reuse_scratch=True)
            registration.bind()
            gx0.mul_(1.1)
            gx1.mul_(0.9)
            cq_graph.replay()
        stream.synchronize()
        cq_snaps = (cq0.clone(), cs0.clone(), ch0.clone(), cq1.clone(), cs1.clone(), cr2.clone())
        comm.reset_staging_slot()
        ecq = run_consecutive_quant_step(reuse_scratch=False)
        for got, exp in zip(cq_snaps, ecq, strict=True):
            torch.testing.assert_close(
                got.float() if got.dtype == torch.float8_e4m3fn else got,
                exp.float() if exp.dtype == torch.float8_e4m3fn else exp,
                rtol=0,
                atol=0,
            )

        # Odd-count TP2 ping-pong graph: 2 consecutive replays without manual slot reset.
        def run_odd_pingpong_step(*, skip_end_barrier: bool = False):
            p0 = comm.projection_output(rows)
            assert p0 is not None
            p0.copy_(gx0)
            return comm.forward(p0, gres, w, 1e-6, skip_end_barrier=skip_end_barrier)

        stream.wait_stream(torch.musa.current_stream(device))
        with torch.musa.stream(stream):
            comm.reset_staging_slot()
            with prepare_tp_norm_inputs() as registration:
                run_odd_pingpong_step(skip_end_barrier=False)
            odd_graph = torch.musa.MUSAGraph()
            with registration.capture(), torch.musa.graph(odd_graph, stream=stream):
                obf, orend = run_odd_pingpong_step(skip_end_barrier=False)
            registration.bind()
            gx0.mul_(1.05)
            odd_graph.replay()
            gx0.mul_(0.95)
            odd_graph.replay()
        stream.synchronize()
        obf_snap, orend_snap = obf.clone(), orend.clone()
        eobf, eorend = run_odd_pingpong_step(skip_end_barrier=False)
        torch.testing.assert_close(obf_snap, eobf, rtol=0, atol=0)
        torch.testing.assert_close(orend_snap, eorend, rtol=0, atol=0)

        # Odd-count capture ending with skip_end_barrier=True must be rejected.
        with torch.musa.stream(stream):
            comm.reset_staging_slot()
            with prepare_tp_norm_inputs() as registration:
                run_odd_pingpong_step(skip_end_barrier=False)
            bad_graph = torch.musa.MUSAGraph()
            with (
                pytest.raises(RuntimeError, match="odd call count"),
                registration.capture(),
                torch.musa.graph(bad_graph, stream=stream),
            ):
                run_odd_pingpong_step(skip_end_barrier=True)
        stream.synchronize()
        comm.reset_staging_slot()

        # rows > 256 must fall back to fresh allocations instead of scratch buffers.
        big_rows = 260
        big_x = torch.randn(big_rows, 5120, dtype=torch.bfloat16, device=device) * 0.1
        big_res = torch.randn(big_rows, 5120, dtype=torch.bfloat16, device=device) * 0.1
        big_p = comm.projection_output(big_rows)
        assert big_p is not None
        big_p.copy_(big_x)
        bq, bs, br, bh = comm.forward_quantized(
            big_p, big_res, w, 1e-6, keep_hidden=True, skip_end_barrier=False, reuse_scratch=True
        )
        assert bq.data_ptr() != comm._norm_q_scratch.data_ptr()
        assert br.data_ptr() != comm._residual_scratch.data_ptr()
        assert bh is not None and bh.data_ptr() != comm._norm_bf16_scratch.data_ptr()
        big_p_ref = comm.projection_output(big_rows)
        assert big_p_ref is not None
        big_p_ref.copy_(big_x)
        ebq, ebs, ebr, ebh = comm.forward_quantized(
            big_p_ref, big_res, w, 1e-6, keep_hidden=True, skip_end_barrier=False, reuse_scratch=False
        )
        torch.testing.assert_close(bq.float(), ebq.float(), rtol=0, atol=0)
        torch.testing.assert_close(bs, ebs, rtol=0, atol=0)
        torch.testing.assert_close(br, ebr, rtol=0, atol=0)
        torch.testing.assert_close(bh, ebh, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _has_musa() or torch.musa.device_count() < 2, reason="2+ MUSA GPUs required")
def test_tp2_dual_pingpong_and_musa_graph_replay() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_tp2_worker, args=(2, port), nprocs=2, join=True)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
@torch.inference_mode()
def test_qwen4_ple_prefetch_across_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import closing

    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadata
    from xllm.python_v2.platforms.musa.execution_metadatas.ple_metadata import PleCache, PleMetadata
    from xllm.python_v2.platforms.musa.models.qwen4 import Qwen4Config, Qwen4Model

    device, dtype = torch.device("musa:0"), torch.bfloat16
    cfg = Qwen4Config(
        2048,
        1,
        16,
        2,
        256,
        512,
        32,
        ("full_attention",),
        split_ngram_parts=1,
        ple_layer_ids=(1,),
        num_experts=8,
        max_position_embeddings=128,
    )
    with torch.musa.stream(torch.musa.Stream(device=device)), closing(Qwen4Model(cfg, dtype, device)) as model:
        ple = model.layers[0].ple
        worker = model._ple_worker
        for param in ple.parameters():
            param.normal_(std=0.02)
        table = {
            "layer_multipliers": torch.tensor([3, 5, 7]),
            "ngram_heads_vocab_sizes": torch.full((16,), 31),
            "ngram_heads_offsets": torch.arange(16) * 31,
            "ngram_embedding.shard_0.weight": torch.randn(16 * 31, 128, dtype=dtype),
        }
        ple.load_table(table.__getitem__)
        history = torch.arange(12, device=device).view(6, 1, 2)
        conv = torch.randn(6, 1, 9, 8192, dtype=dtype, device=device)
        history[0].zero_()
        conv[0].zero_()
        caches = [PleCache(history.clone(), conv.clone()) for _ in range(2)]
        for ids, bounds, reads, writes, valid in (
            ([], (0, 0), [0], [0], [False]),
            ([1, 2], (0, 0, 2), [0, 0], [0, 1], [False, False]),
            ([9, 8, cfg.eos_token_id, 6, 5, 4], (0, 3, 4, 6), [2, 1, 2], [3, 4, -1], [False, True, True]),
            ([7, 8, 9, 10, 11, 12], (0, 2, 5, 6), [4, 3, 1], [2, 1, -1], [True, True, False]),
        ):
            tokens = torch.tensor(ids, dtype=torch.long, device=device)
            streams = torch.randn(len(ids), 4, 2048, dtype=dtype, device=device)
            meta = GdnMetadata(
                {},
                tokens.new_tensor(reads),
                tokens.new_tensor(writes),
                torch.tensor(valid, device=device),
                tokens.new_tensor(bounds),
                True,
                cu_seqlens_host=bounds,
            )
            outputs = []
            for prefetch, cache in zip((True, False), caches, strict=True):
                metadata = PleMetadata({0: cache})
                with set_forward_context(ForwardContext({GdnMetadata: meta, PleMetadata: metadata})):
                    pending = ple.prefetch_prefill(meta, tokens, worker) if prefetch else None
                    assert (pending is not None) == (prefetch and bool(ids))
                    outputs.append(ple(streams, tokens, pending))
            torch.testing.assert_close(*outputs, rtol=0, atol=0)
            torch.testing.assert_close(caches[0].tokens, caches[1].tokens)
            torch.testing.assert_close(caches[0].convolution, caches[1].convolution, rtol=0, atol=0)
            for slot in (0, 5):
                torch.testing.assert_close(caches[0].tokens[slot], history[slot])
                torch.testing.assert_close(caches[0].convolution[slot], conv[slot], rtol=0, atol=0)

        submitted = []
        submit = worker.submit

        def record_submit(*args: object, **kwargs: object) -> object:
            future = submit(*args, **kwargs)
            submitted.append(future)
            return future

        def fail_embedding(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...]) -> None:
            raise RuntimeError("embedding interrupted")

        monkeypatch.setattr(worker, "submit", record_submit)
        model.embed_tokens.register_forward_pre_hook(fail_embedding)
        context = ForwardContext({GdnMetadata: meta, PleMetadata: metadata})
        with set_forward_context(context), pytest.raises(RuntimeError, match="embedding interrupted"):
            model(tokens, torch.arange(len(tokens), device=device))
        assert len(submitted) == 1 and submitted[0].done()
    with pytest.raises(RuntimeError, match="shutdown"):
        submit(int)


@torch.no_grad()
def _check_qwen4_moe_tp(device: torch.device, rank: int, world_size: int, fp8: bool) -> None:
    from dataclasses import replace

    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
    from xllm.python_v2.platforms.musa.models.qwen4 import Qwen4Config, Qwen4Model

    dtype = torch.bfloat16
    cfg = Qwen4Config(
        512, 1, 4, 4, 256, 512, 32, ("full_attention",), num_experts=8, fp8=fp8, max_position_embeddings=128
    )
    reference = Qwen4Model(cfg, dtype, device)
    parallel = Qwen4Model(replace(cfg, tp_rank=rank, tp_size=world_size), dtype, device)
    generator = torch.Generator().manual_seed(417)
    weights = {}
    for name, param in reference.named_parameters():
        if name.endswith("down_and_inject.weight"):
            prefix = name.removesuffix("down_and_inject.weight")
            weights[prefix + "input_mix_weight_down.weight"] = torch.zeros(cfg.hc_lowrank, param.size(1), dtype=dtype)
            weights[prefix + "block_inject_weight.weight"] = torch.zeros(cfg.hc_count, param.size(1), dtype=dtype)
        elif ".mlp." in name:
            weights[name] = torch.randn(param.shape, generator=generator, dtype=dtype) * 0.04
        else:
            weights[name] = torch.zeros(param.shape, dtype=dtype)
    for proj, rows in (("q", 2048), ("k", 1024), ("v", 1024)):
        weights[f"layers.0.self_attn.{proj}_proj.weight"] = torch.zeros(rows, cfg.hidden_size, dtype=dtype)
    experts = "layers.0.mlp.experts."
    if fp8:
        for expert in range(cfg.num_experts):
            for proj in ("gate", "up", "down"):
                key = f"{experts}{expert}.{proj}_proj."
                weights[key + "weight"] = torch.randn(512, 512, generator=generator).to(torch.float8_e4m3fn)
                weights[key + "weight_scale_inv"] = torch.rand(4, 4, generator=generator) * 0.04 + 0.02
    else:
        weights[experts + "gate_up_proj"] = torch.randn(8, 1024, 512, generator=generator, dtype=dtype) * 0.04
        weights[experts + "down_proj"] = torch.randn(8, 512, 512, generator=generator, dtype=dtype) * 0.04
    checkpoint = {"model.language_model." + name: value for name, value in weights.items()}
    full, shard = reference.layers[0].mlp, parallel.layers[0].mlp
    hidden = torch.randn(32, 512, generator=generator, dtype=dtype).to(device)
    for branch in ("both", "shared", "routed"):
        for model in (reference, parallel):
            model.load_weights([checkpoint])
            mlp = model.layers[0].mlp
            if branch == "routed":
                mlp.shared_expert.down_proj.weight.zero_()
            elif branch == "shared":
                mlp.down.zero_()
        if branch == "both":
            for name, axis in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
                expected = getattr(full.shared_expert, name).weight.chunk(world_size, axis)[rank]
                torch.testing.assert_close(getattr(shard.shared_expert, name).weight, expected, rtol=0, atol=0)
        for rows, prefill in ((32, True), (4, False), (16, False)):
            slots = torch.arange(rows, dtype=torch.int32, device=device)
            meta = PagedAttentionMetadata(
                {},
                slots,
                None,
                slots.new_tensor([rows]),
                slots.new_tensor([0, rows]),
                (rows,),
                None,
                rows,
                rows,
                prefill,
            )
            with set_forward_context(ForwardContext({PagedAttentionMetadata: meta})):
                expected = full(hidden[:rows]).float()
                total = shard._forward_local(hidden[:rows]).float()
                if not prefill and rows == 16:
                    parts = [shard._forward_local(part) for part in hidden[:rows].split(4)]
                    torch.testing.assert_close(total, torch.cat(parts).float(), rtol=0, atol=0)
                dist.all_reduce(total)
                actual = shard(hidden[:rows]).float()
            for result in (total, actual):
                error = (result - expected).norm() / expected.norm()
                assert error < 0.01, (world_size, fp8, branch, rows, error.item())


@torch.no_grad()
def _check_qwen4_ple_tp(device: torch.device, rank: int, world_size: int, fp8: bool) -> None:
    from dataclasses import replace

    from xllm.python_v2.platforms.musa.models.qwen4 import Qwen4Config
    from xllm.python_v2.platforms.musa.ops.ple import PLE

    cfg = Qwen4Config(
        512, 1, 4, 4, 256, 512, 32, ("full_attention",), split_ngram_parts=3, instance_role="DECODE", fp8=fp8
    )
    dtype = torch.bfloat16
    weights = {
        "layer_multipliers": torch.tensor([3, 5, 7]),
        "ngram_heads_vocab_sizes": torch.full((16,), 31),
        "ngram_heads_offsets": torch.arange(16) * 31,
        "ngram_embedding.weight_scale": torch.tensor(0.125),
    }
    table = torch.randn(504, 128, generator=torch.Generator().manual_seed(317))
    for index, part in enumerate(table.chunk(3)):
        weights[f"ngram_embedding.shard_{index}.weight"] = part.to(torch.float8_e4m3fn if fp8 else dtype)
    reference = PLE(cfg, 0, dtype, device)
    parallel = PLE(replace(cfg, tp_rank=rank, tp_size=world_size), 0, dtype, device)
    for layer in (reference, parallel):
        layer.load_table(weights.__getitem__)
    assert parallel.table.is_pinned() and parallel.table.size(0) == 16 * 31 // world_size
    sequences = torch.tensor([[7, cfg.eos_token_id, 13, 2, 3, 4], [5, 9, 10, 11, cfg.eos_token_id, 12]])
    expected = torch.empty(8, cfg.ple_embed_dim, dtype=dtype)
    reference._gather_embedding(sequences, expected)
    windows = sequences.unfold(1, cfg.ngram_size, 1).reshape(-1, cfg.ngram_size)
    actual = parallel._tp_embedding(windows.to(device))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    history = torch.zeros(2, 4, 2, dtype=torch.long, device=device)
    history[1, 2].copy_(sequences[0, :2])
    history[0, 1].copy_(sequences[1, :2])
    reads = torch.tensor([6, 1], dtype=torch.int32, device=device)
    tokens = sequences[:, 2:].flatten().to(device=device, dtype=torch.int32)
    verified = parallel._tp_embedding(tokens, checkpoint=(history, reads))
    torch.testing.assert_close(verified.cpu(), expected, rtol=0, atol=0)


def _qwen4_tp_hc_worker(rank: int, world_size: int, port: int) -> None:
    from types import SimpleNamespace

    from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
    from xllm.python_v2.platforms.musa.ops.distributed.all_reduce_norm import (
        get_tp_all_reduce_norm,
        prepare_tp_norm_inputs,
    )
    from xllm.python_v2.platforms.musa.ops.hyper_connection import HyperConnection

    torch.musa.set_device(rank)
    device = torch.device("musa", rank)
    dist.init_process_group("mccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    distributed.register_group("tp", dist.group.WORLD, device=device)
    try:
        comm = get_tp_all_reduce_norm(device, hidden=2048, tp_size=world_size, max_rows=4097, eager_staging=False)
        assert comm is not None and not comm._staging_slots and not comm._input_buffers
        torch.manual_seed(1234)
        stream = torch.musa.Stream(device=device)
        with torch.musa.stream(stream):
            config = SimpleNamespace(hidden_size=2048, hc_count=4, hc_lowrank=256, rms_norm_eps=1e-6)
            hc = HyperConnection(config, torch.bfloat16, device)
            hc.tp_norm = comm
            weight = torch.randn(8192, dtype=torch.bfloat16).to(device)
            with torch.no_grad():
                hc.hc_norm.weight.copy_(weight)
            hc_rows = (4, 30, 31, 121) if world_size == 2 else (40, 41)
            for rows in hc_rows:
                streams = torch.randn(rows, 4, 2048, dtype=torch.bfloat16).to(device)
                injection = torch.randn(rows, 4, dtype=torch.bfloat16).to(device)
                original = streams.clone()
                local = torch.zeros(rows, 2048, dtype=torch.bfloat16, device=device)
                routed = torch.zeros_like(local)
                with prepare_tp_norm_inputs() as registration:
                    hc.combine_and_norm(streams, local, injection)
                    comm.reduce(routed)
                graph = torch.musa.MUSAGraph()
                with registration.capture(), torch.musa.graph(graph, stream=stream, capture_error_mode="relaxed"):
                    mixed, normed = hc.combine_and_norm(streams, local, injection)
                    reduced = comm.reduce(routed)
                resources = registration.bind()
                assert resources
                for _ in range(2):
                    projections = torch.randn(world_size, rows, 2048, dtype=torch.bfloat16)
                    local.copy_(projections[rank])
                    routed.copy_(-projections[rank])
                    graph.replay()
                    total = sum(projections.float().unbind()).bfloat16().to(device)
                    reference = torch.ops.xllm_ops.qwen4_hc_combine_and_norm(original, total, injection, weight, 1e-6)
                    torch.testing.assert_close(mixed, reference[0], rtol=0, atol=0)
                    torch.testing.assert_close(normed, reference[1], rtol=0, atol=0)
                    torch.testing.assert_close(reduced, -total, rtol=0, atol=0)
                    torch.testing.assert_close(local, projections[rank].to(device), rtol=0, atol=0)
                    torch.testing.assert_close(streams, original, rtol=0, atol=0)
                    assert torch.isfinite(normed).all()
            if world_size == 4:
                torch.manual_seed(1234 + rank)
                for rows in (2048, 2049, 4096, 4097):
                    shard = torch.zeros(rows, 512, device=device, dtype=torch.bfloat16)
                    with prepare_tp_norm_inputs() as registration:
                        distributed.tp_all_gather(shard, dim=-1, world_size=world_size)
                        distributed.tp_argmax(shard, world_size)
                    graph = torch.musa.MUSAGraph()
                    with registration.capture(), torch.musa.graph(graph, stream=stream, capture_error_mode="relaxed"):
                        gathered = distributed.tp_all_gather(shard, dim=-1, world_size=world_size)
                        tokens = distributed.tp_argmax(shard, world_size)
                    resources = registration.bind()
                    assert resources
                    peers = [torch.empty_like(shard) for _ in range(world_size)]
                    for _ in range(2):
                        shard.normal_()
                        graph.replay()
                        dist.all_gather(peers, shard)
                        expected = torch.cat(peers, dim=-1)
                        torch.testing.assert_close(gathered, expected, rtol=0, atol=0)
                        torch.testing.assert_close(tokens, expected.argmax(-1))
        stream.synchronize()
        for fp8 in (False, True):
            _check_qwen4_ple_tp(device, rank, world_size, fp8)
            _check_qwen4_moe_tp(device, rank, world_size, fp8)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _has_musa() or torch.musa.device_count() < 2, reason="2+ MUSA GPUs required")
def test_qwen4_tp_hc_graph_replay_and_moe_reduction() -> None:
    for world_size in (2, 4) if torch.musa.device_count() >= 4 else (2,):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        mp.spawn(_qwen4_tp_hc_worker, args=(world_size, port), nprocs=world_size, join=True)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
@pytest.mark.parametrize("counts", [(0, 1, 15, 16, 0, 17, 0, 15), (64, 0, 0, 0, 48, 17, 0, 7)])
def test_qwen4_bf16_decode_expert_tiles(counts: tuple[int, ...]) -> None:
    from mate.gemm import ragged_m_moe_gemm_16bit

    from xllm.python_v2.platforms.musa.ops.tilelang.qwen4_moe import bf16_expert_gemm

    torch.manual_seed(47)
    routing = torch.tensor(counts, dtype=torch.int32, device="musa")
    ends = routing.cumsum(0, dtype=torch.int32)
    for depth, width in ((256, 2048), (2048, 512)):
        inputs = torch.randn(sum(counts), depth, dtype=torch.bfloat16, device="musa")
        weight = inputs.new_empty(len(counts), width, depth).normal_(std=0.02)
        reference = inputs.new_empty(len(inputs), width)
        ragged_m_moe_gemm_16bit(inputs, weight, routing, reference, gemm_mode="per_expert")
        actual = torch.full_like(reference, torch.nan)
        bf16_expert_gemm(inputs, weight, ends, actual)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_qwen4_moe_bf16_topk_and_assignment_order() -> None:
    torch.manual_seed(1234)
    decode = torch.ops.xllm_ops.qwen4_moe_decode_fused
    gemv = torch.ops.xllm_ops.qwen4_moe_gemv
    for experts, width, intermediate in ((17, 2048, 256), (256, 256, 128)):
        hidden = torch.randn(64, width, dtype=torch.bfloat16, device="musa")
        gate_up = torch.randn(experts, 2 * intermediate, width, dtype=torch.bfloat16, device="musa") * 0.02
        down = torch.randn(experts, width, intermediate, dtype=torch.bfloat16, device="musa") * 0.02
        logits = torch.randn(64, experts, dtype=torch.bfloat16)
        logits[0, ::2] = -0.0
        logits[0, 1::2] = 0.0
        logits[1].copy_(-logits[1].abs())
        logits[2, ::2] = 4.0
        logits = logits.to("musa")
        for rows in (1, 7, 8, 9, 15, 16, 17, 63, 64):
            result = decode(hidden[:rows], logits[:rows], gate_up, None, down, None)
            reference = torch.cat(
                [
                    decode(x, scores.float(), gate_up, None, down, None)
                    for x, scores in zip(hidden[:rows].split(1), logits[:rows].split(1), strict=True)
                ]
            )
            assert torch.isfinite(result).all()
            torch.testing.assert_close(result, reference, rtol=0, atol=0)

    merged = torch.cat((hidden, hidden.roll(1, 0), logits, hidden[:, :8]), dim=1)
    router, gate, activated = torch.ops.xllm_ops.qwen4_moe_split_prefill(merged, 256, 256)
    expected = (*torch.ops.xllm_ops.moe_fused_topk(router, 8, True, "softmax"), gate, activated)
    actual = torch.ops.xllm_ops.qwen4_moe_split_and_topk(merged, 256)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    ids = torch.randint(0, 16, (64, 8), dtype=torch.int32, device="musa")
    weights = torch.rand(64, 8, dtype=torch.float32, device="musa")
    for rows in (9, 64):
        result = gemv(hidden[:rows], ids[:rows], weights[:rows], gate_up, None, down, None)
        expected = torch.cat(
            [
                gemv(row, choices, scores, gate_up, None, down, None)
                for row, choices, scores in zip(hidden[:rows].split(1), ids[:rows].split(1), weights[:rows].split(1))
            ]
        )
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_qwen3_5_sparse_dict_caches_path_a(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Qwen3_5Attention resolves sparse dict caches when layer_id >= len(caches)."""
    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
    from xllm.python_v2.platforms.musa.models import qwen3_5 as q35_mod
    from xllm.python_v2.platforms.musa.models.qwen3_5 import (
        Qwen3_5Attention,
        Qwen3_5Config,
    )
    from xllm.python_v2.platforms.musa.ops.fp8_linear import MusaFP8RowParallelLinear
    from xllm.python_v2.platforms.musa.ops.rotary import PartialRotaryEmbedding

    device = torch.device("musa:0")
    dtype = torch.bfloat16
    layer_id = 19
    cfg = Qwen3_5Config.from_dict(
        {
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 20,
            "num_attention_heads": 12,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 1024,
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000.0,
            "tp_size": 1,
            "tp_rank": 0,
            "dp_size": 1,
            "dp_rank": 0,
            "layer_types": ["linear_attention" if i < 19 else "full_attention" for i in range(20)],
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        }
    )
    rotary = PartialRotaryEmbedding(256, 64, 4096, 10000000.0, dtype, device)
    attn = Qwen3_5Attention(cfg, layer_id, dtype, device, rotary)
    attn.o_proj = MusaFP8RowParallelLinear(
        attn.o_proj,
        (
            torch.zeros(cfg.hidden_size, attn.q_size, dtype=torch.float8_e4m3fn, device=device),
            torch.ones(cfg.hidden_size // 128, attn.q_size // 128, dtype=torch.float32, device=device),
        ),
    )

    seq_len = 16
    qkv_out = torch.randn(seq_len, 2 * attn.q_size + 2 * attn.kv_size, dtype=dtype, device=device) * 0.1
    monkeypatch.setattr(attn.qkv_proj, "forward", lambda _h: qkv_out)

    calls = {"fa3_gate_quant": 0, "o_proj_quant": 0}
    orig_fa3 = q35_mod.fa3_fp8_contig_gqa6_gate_quant

    def spy_fa3(*args, **kwargs):
        calls["fa3_gate_quant"] += 1
        return orig_fa3(*args, **kwargs)

    monkeypatch.setattr(q35_mod, "fa3_fp8_contig_gqa6_gate_quant", spy_fa3)
    monkeypatch.setattr(
        attn.o_proj,
        "forward_quantized",
        lambda q, s, output=None: (
            calls.__setitem__("o_proj_quant", calls["o_proj_quant"] + 1)
            or torch.zeros(q.shape[0], cfg.hidden_size, dtype=dtype, device=device)
        ),
    )

    k_cache = torch.zeros(4, 64, 2, 256, dtype=torch.float8_e4m3fn, device=device)
    v_cache = torch.zeros(4, 64, 2, 256, dtype=torch.float8_e4m3fn, device=device)
    metadata = PagedAttentionMetadata(
        caches={layer_id: (k_cache, v_cache)},
        slot_mapping=torch.arange(seq_len, dtype=torch.int32, device=device),
        block_table=torch.zeros(1, 2, dtype=torch.int32, device=device),
        kv_seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
        cu_seqlens=torch.tensor([0, seq_len], dtype=torch.int32, device=device),
        query_lengths=(seq_len,),
        kv_lengths=(seq_len,),
        max_query_len=seq_len,
        max_seq_len=seq_len,
        is_prefill=True,
        is_graph=False,
    )
    hidden = torch.randn(seq_len, cfg.hidden_size, dtype=dtype, device=device)
    positions = torch.arange(seq_len, dtype=torch.int64, device=device)

    with set_forward_context(ForwardContext(execution_contexts={PagedAttentionMetadata: metadata})):
        out = attn(positions, hidden)

    assert out.shape == (seq_len, cfg.hidden_size)
    assert calls["fa3_gate_quant"] == 1
    assert calls["o_proj_quant"] == 1
    assert k_cache[0, :seq_len].float().abs().sum().item() > 0
    assert v_cache[0, :seq_len].float().abs().sum().item() > 0


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_qwen3_5_fp8_kv_unaligned_rotary_falls_back_to_normal_rope(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify head_dim=256, rotary_dim=60 skips fused FP8 RoPE and uses normal RoPE + FP8 KV write/query cast."""
    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
    from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5Attention, Qwen3_5Config
    from xllm.python_v2.platforms.musa.ops.attention import fa3_kernels
    from xllm.python_v2.platforms.musa.ops.rotary import PartialRotaryEmbedding

    device = torch.device("musa:0")
    dtype = torch.bfloat16
    layer_id = 0
    cfg = Qwen3_5Config.from_dict(
        {
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 1,
            "num_attention_heads": 12,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 1024,
            "partial_rotary_factor": 60 / 256,
            "rope_theta": 10000000.0,
            "tp_size": 1,
            "tp_rank": 0,
            "dp_size": 1,
            "dp_rank": 0,
            "layer_types": ["full_attention"],
        }
    )
    rotary = PartialRotaryEmbedding(256, 60, 4096, 10000000.0, dtype, device)
    attn = Qwen3_5Attention(cfg, layer_id, dtype, device, rotary)

    seq_len = 8
    qkv_out = torch.randn(seq_len, 2 * attn.q_size + 2 * attn.kv_size, dtype=dtype, device=device) * 0.1
    monkeypatch.setattr(attn.qkv_proj, "forward", lambda _h: qkv_out)

    calls = {"fused_fp8": 0, "rotary": 0, "reshape_cache": 0, "query_cast": 0, "paged_prefill": 0}
    orig_fused_fp8 = torch.ops.xllm_ops.fused_qk_norm_partial_mrope_fp8
    orig_rotary = attn.rotary.forward
    orig_reshape = fa3_kernels.reshape_paged_cache
    orig_query_cast = torch.ops.xllm_ops.query_cast_fp8_e4m3

    def spy_fused_fp8(*args, **kwargs):
        calls["fused_fp8"] += 1
        return orig_fused_fp8(*args, **kwargs)

    def spy_rotary(*args, **kwargs):
        calls["rotary"] += 1
        return orig_rotary(*args, **kwargs)

    def spy_reshape(*args, **kwargs):
        calls["reshape_cache"] += 1
        return orig_reshape(*args, **kwargs)

    def spy_query_cast(q):
        calls["query_cast"] += 1
        return orig_query_cast(q)

    def spy_paged_prefill(*args, **kwargs):
        calls["paged_prefill"] += 1
        q_in = fa3_kernels.prepare_paged_query(args[0], args[1].dtype)
        assert q_in.dtype == torch.float8_e4m3fn
        return torch.zeros(q_in.shape, dtype=dtype, device=device)

    monkeypatch.setattr(torch.ops.xllm_ops, "fused_qk_norm_partial_mrope_fp8", spy_fused_fp8)
    monkeypatch.setattr(attn.rotary, "forward", spy_rotary)
    monkeypatch.setattr(fa3_kernels, "reshape_paged_cache", spy_reshape)
    monkeypatch.setattr(torch.ops.xllm_ops, "query_cast_fp8_e4m3", spy_query_cast)
    monkeypatch.setattr(
        fa3_kernels,
        "prepare_paged_prefill_scheduler",
        lambda *args, **kwargs: torch.empty(1, dtype=torch.int32, device=device),
    )
    monkeypatch.setattr(fa3_kernels, "paged_prefill_attention", spy_paged_prefill)

    k_cache = torch.zeros(2, 64, 2, 256, dtype=torch.float8_e4m3fn, device=device)
    v_cache = torch.zeros(2, 64, 2, 256, dtype=torch.float8_e4m3fn, device=device)
    metadata = PagedAttentionMetadata(
        caches={layer_id: (k_cache, v_cache)},
        slot_mapping=torch.arange(seq_len, dtype=torch.int32, device=device),
        block_table=torch.zeros(1, 1, dtype=torch.int32, device=device),
        kv_seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
        cu_seqlens=torch.tensor([0, seq_len], dtype=torch.int32, device=device),
        query_lengths=(seq_len,),
        kv_lengths=(seq_len,),
        max_query_len=seq_len,
        max_seq_len=seq_len,
        is_prefill=True,
        is_graph=False,
    )
    hidden = torch.randn(seq_len, cfg.hidden_size, dtype=dtype, device=device)
    positions = torch.arange(seq_len, dtype=torch.int64, device=device)

    assert not attn._can_use_fp8_kv_path(qkv_out, positions, metadata, k_cache, v_cache, True)
    with set_forward_context(ForwardContext(execution_contexts={PagedAttentionMetadata: metadata})):
        out = attn(positions, hidden)

    assert out.shape == (seq_len, cfg.hidden_size)
    assert calls["fused_fp8"] == 0
    assert calls["rotary"] == 2
    assert calls["reshape_cache"] == 1
    assert calls["paged_prefill"] == 1
    assert calls["query_cast"] == 1
    assert k_cache[0, :seq_len].float().abs().sum().item() > 0
    assert v_cache[0, :seq_len].float().abs().sum().item() > 0


def test_musa_executor_supports_unscaled_fp8_kv_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MusaExecutor checks actual loaded model capabilities for FP8 KV cache."""
    from types import SimpleNamespace

    from xllm.python_v2.platforms.musa import executor as musa_executor
    from xllm.python_v2.platforms.musa.models.base import PyModelBase
    from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5ForCausalLM
    from xllm.python_v2.platforms.musa.models.qwen4 import Qwen4ForCausalLM
    from xllm.python_v2.platforms.musa.models.speculative.qwen3_5_mtp import Qwen3_5MtpForCausalLM
    from xllm.python_v2.platforms.musa.models.speculative.qwen3_dflash2 import DFlash2Qwen3ForCausalLM

    class _UnsupportedModel(PyModelBase):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Identity()
            self.lm_head = None

    def _make_executor(models: dict[str, object]) -> musa_executor.MusaExecutor:
        backend = SimpleNamespace(models=models)
        monkeypatch.setattr(musa_executor.ModelExecutor, "from_model", lambda *args, **kwargs: backend)
        return musa_executor.MusaExecutor(
            next(iter(models.values())),
            {"device": "cpu", "max_tokens_per_batch": 64, "dp_size": 1},
            8,
        )

    base_qwen_cfg = {
        "device": "cpu",
        "dtype": "bfloat16",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 256,
        "layer_types": ["full_attention"],
    }
    qwen_model = Qwen3_5ForCausalLM(base_qwen_cfg)
    assert _make_executor({"main": qwen_model}).supports_unscaled_fp8_kv_cache()

    qwen4_model = Qwen4ForCausalLM({**base_qwen_cfg, "num_experts": 8, "ple_layer_ids": []})
    assert not _make_executor({"main": qwen4_model}).supports_unscaled_fp8_kv_cache()

    qwen_linear_only = Qwen3_5ForCausalLM({**base_qwen_cfg, "layer_types": ["linear_attention"]})
    assert not _make_executor({"main": qwen_linear_only}).supports_unscaled_fp8_kv_cache()

    mtp_model = Qwen3_5MtpForCausalLM(base_qwen_cfg)
    assert _make_executor({"draft": mtp_model}).supports_unscaled_fp8_kv_cache()

    dflash2_cfg = {
        "device": "cpu",
        "dtype": "bfloat16",
        "model_type": "qwen3_dflash2",
        "is_draft_engine": True,
        "num_speculative_tokens": 3,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 256,
        "use_sliding_window": True,
        "sliding_window": 4,
        "dflash2_block_size": 4,
        "dflash2_conv_group_size": 2,
        "dflash2_conv_kernel_size": 2,
        "dflash2_selector_rank": 16,
        "dflash2_selector_top_k": 4,
        "dflash_config": {"target_layer_ids": [0], "mask_token_id": 1},
    }
    dflash2_model = DFlash2Qwen3ForCausalLM(dflash2_cfg)
    monkeypatch.setattr(
        musa_executor.ModelExecutor,
        "from_model",
        lambda *args, **kwargs: SimpleNamespace(models={"draft": dflash2_model}),
    )
    dflash2_exec = musa_executor.MusaExecutor(
        dflash2_model,
        {
            "device": "cpu",
            "model_type": "qwen3_dflash2",
            "is_draft_engine": True,
            "num_speculative_tokens": 3,
            "max_tokens_per_batch": 64,
            "dp_size": 1,
        },
        8,
    )
    assert dflash2_exec.supports_unscaled_fp8_kv_cache()

    assert not _make_executor({"main": _UnsupportedModel()}).supports_unscaled_fp8_kv_cache()
    assert not _make_executor({"main": qwen_model, "other": _UnsupportedModel()}).supports_unscaled_fp8_kv_cache()


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_fused_swiglu_quant_fp8_large_rows() -> None:
    """Verify fused_swiglu_quant_fp8 launches and matches ref when num_rows > 65535."""
    dev = torch.device("musa", 0)
    torch.manual_seed(11)
    num_rows = 65536
    gu = torch.randn(num_rows, 256, dtype=torch.bfloat16, device=dev) * 0.5
    oq, os_ = torch.ops.xllm_ops.fused_swiglu_quant_fp8(gu, 128)
    assert oq.shape == (num_rows, 128) and oq.dtype == torch.float8_e4m3fn
    assert os_.shape == (num_rows, 1) and os_.dtype == torch.float32
    assert torch.isfinite(os_).all()
    for row in (0, 65535):
        deq = oq[row].float() * os_[row].float()
        g_part, u_part = gu[row].chunk(2, dim=-1)
        ref = torch.nn.functional.silu(g_part.float()) * u_part.float()
        assert torch.nn.functional.cosine_similarity(deq, ref, dim=0).item() > 0.995


def _assert_check_aborts(body: str) -> None:
    import subprocess
    import sys

    script = "import torch, torch_musa, xllm_export\n" + body
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode != 0, f"Expected CHECK abort, exited 0. stderr={proc.stderr}"
    assert "Check failed:" in proc.stderr, f"Expected glog Check failed message, got: {proc.stderr}"


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_gather_fp8_paged_kv_contiguous_page_sizes_and_validation() -> None:
    """Verify 128-token TileN alignment for non-64 page sizes and input validation."""
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
    from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5Attention, Qwen3_5Config
    from xllm.python_v2.platforms.musa.ops.fp8_linear import MusaFP8RowParallelLinear
    from xllm.python_v2.platforms.musa.ops.rotary import PartialRotaryEmbedding

    dev = torch.device("musa", 0)
    torch.manual_seed(12)
    kv_heads, hd = 2, 256
    for page_size, seqused in ((16, 37), (32, 70)):
        num_blocks = 8
        k_cache = (torch.randn(num_blocks, page_size, kv_heads, hd, dtype=torch.bfloat16, device=dev) * 0.5).to(
            torch.float8_e4m3fn
        )
        v_cache = (torch.randn(num_blocks, page_size, kv_heads, hd, dtype=torch.bfloat16, device=dev) * 0.5).to(
            torch.float8_e4m3fn
        )
        active_blocks = (seqused + page_size - 1) // page_size
        page_table = torch.tensor([[5, 2, 7, 1][:active_blocks]], dtype=torch.int32, device=dev)
        seqused_k = torch.tensor([seqused], dtype=torch.int32, device=dev)
        k_contig, v_contig = torch.ops.xllm_ops.gather_fp8_paged_kv_contiguous(k_cache, v_cache, page_table, seqused_k)
        assert k_contig.shape[1] % 128 == 0 and k_contig.shape[1] >= seqused
        assert v_contig.shape == k_contig.shape
        blocks_flat_k = torch.cat([k_cache[b] for b in page_table[0].tolist()], dim=0)[:seqused]
        blocks_flat_v = torch.cat([v_cache[b] for b in page_table[0].tolist()], dim=0)[:seqused]
        torch.testing.assert_close(k_contig[0, :seqused].float(), blocks_flat_k.float(), rtol=0, atol=0)
        torch.testing.assert_close(v_contig[0, :seqused].float(), blocks_flat_v.float(), rtol=0, atol=0)
        assert (k_contig[0, seqused:].view(torch.uint8) == 0).all()
        assert (v_contig[0, seqused:].view(torch.uint8) == 0).all()

    # Invalid dtype / device / empty seqused_k must fail CHECK
    setup = (
        "dev = torch.device('musa', 0)\n"
        "k64 = torch.zeros(4, 64, 2, 256, dtype=torch.float8_e4m3fn, device=dev)\n"
        "v64 = torch.zeros_like(k64)\n"
        "pt_ok = torch.zeros(1, 2, dtype=torch.int32, device=dev)\n"
        "sq_ok = torch.tensor([10], dtype=torch.int32, device=dev)\n"
    )
    _assert_check_aborts(
        setup + "torch.ops.xllm_ops.gather_fp8_paged_kv_contiguous(k64, v64, pt_ok.to(torch.int64), sq_ok)\n"
    )
    _assert_check_aborts(
        setup + "torch.ops.xllm_ops.gather_fp8_paged_kv_contiguous(k64, v64, pt_ok, sq_ok.to(torch.int64))\n"
    )
    _assert_check_aborts(
        setup
        + "torch.ops.xllm_ops.gather_fp8_paged_kv_contiguous(k64, v64, pt_ok, torch.empty(0, dtype=torch.int32, device=dev))\n"
    )
    _assert_check_aborts(setup + "torch.ops.xllm_ops.gather_fp8_paged_kv_contiguous(k64, v64, pt_ok.cpu(), sq_ok)\n")

    # _can_use_contiguous_fp8_prefill guard checks page_size 128-alignment and metadata dtypes
    k64 = torch.zeros(4, 64, kv_heads, hd, dtype=torch.float8_e4m3fn, device=dev)
    v64 = torch.zeros_like(k64)
    cfg = Qwen3_5Config.from_dict(
        {
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 1,
            "num_attention_heads": 12,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 1024,
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000.0,
            "tp_size": 1,
            "tp_rank": 0,
            "dp_size": 1,
            "dp_rank": 0,
            "layer_types": ["full_attention"],
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        }
    )
    rotary = PartialRotaryEmbedding(256, 64, 4096, 10000000.0, torch.bfloat16, dev)
    attn = Qwen3_5Attention(cfg, 0, torch.bfloat16, dev, rotary)
    attn.o_proj = MusaFP8RowParallelLinear(
        attn.o_proj,
        (
            torch.zeros(cfg.hidden_size, attn.q_size, dtype=torch.float8_e4m3fn, device=dev),
            torch.ones(cfg.hidden_size // 128, attn.q_size // 128, dtype=torch.float32, device=dev),
        ),
    )
    gate = torch.empty(8, attn.q_size, dtype=torch.bfloat16, device=dev)
    meta_ok = PagedAttentionMetadata(
        caches={0: (k64, v64)},
        slot_mapping=torch.arange(8, dtype=torch.int32, device=dev),
        block_table=torch.zeros(1, 2, dtype=torch.int32, device=dev),
        kv_seq_lens=torch.tensor([8], dtype=torch.int32, device=dev),
        cu_seqlens=torch.tensor([0, 8], dtype=torch.int32, device=dev),
        query_lengths=(8,),
        kv_lengths=(8,),
        max_query_len=8,
        max_seq_len=8,
        is_prefill=True,
        is_graph=False,
    )
    assert attn._can_use_contiguous_fp8_prefill(meta_ok, k64, gate)
    k48 = torch.zeros(4, 48, kv_heads, hd, dtype=torch.float8_e4m3fn, device=dev)
    assert not attn._can_use_contiguous_fp8_prefill(meta_ok, k48, gate)
    meta_bad_bt = PagedAttentionMetadata(
        caches={0: (k64, v64)},
        slot_mapping=meta_ok.slot_mapping,
        block_table=meta_ok.block_table.to(torch.int64),
        kv_seq_lens=meta_ok.kv_seq_lens,
        cu_seqlens=meta_ok.cu_seqlens,
        query_lengths=(8,),
        kv_lengths=(8,),
        max_query_len=8,
        max_seq_len=8,
        is_prefill=True,
        is_graph=False,
    )
    assert not attn._can_use_contiguous_fp8_prefill(meta_bad_bt, k64, gate)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_fused_qk_norm_partial_mrope_fp8_validation_and_guards() -> None:
    """Verify fused_qk_norm_partial_mrope_fp8 rejects partial cache args, bad dtypes, and unaligned slices."""
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
    from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5Attention, Qwen3_5Config
    from xllm.python_v2.platforms.musa.ops.rotary import PartialRotaryEmbedding

    setup = (
        "dev = torch.device('musa', 0)\n"
        "t, nq, nkv, hd, rdim, eps = 4, 12, 2, 256, 64, 1e-6\n"
        "cols = (2 * nq + 2 * nkv) * hd\n"
        "qkv = torch.randn(t, cols, dtype=torch.bfloat16, device=dev)\n"
        "qw = torch.randn(hd, dtype=torch.bfloat16, device=dev)\n"
        "kw = torch.randn(hd, dtype=torch.bfloat16, device=dev)\n"
        "cos_sin = torch.randn(32, rdim, dtype=torch.bfloat16, device=dev)\n"
        "pos = torch.arange(t, dtype=torch.int64, device=dev)\n"
        "kc = torch.zeros(2, 64, nkv, hd, dtype=torch.float8_e4m3fn, device=dev)\n"
        "vc = torch.zeros_like(kc)\n"
        "slots = torch.arange(t, dtype=torch.int32, device=dev)\n"
    )
    # Partial optional cache arguments (both non-empty and empty) must fail CHECK
    _assert_check_aborts(
        setup
        + "torch.ops.xllm_ops.fused_qk_norm_partial_mrope_fp8(qkv, nq, nkv, hd, rdim, eps, qw, kw, cos_sin, pos, 2 * nq, [], False, kc, vc, None)\n"
    )
    _assert_check_aborts(
        setup
        + "torch.ops.xllm_ops.fused_qk_norm_partial_mrope_fp8(qkv[:0], nq, nkv, hd, rdim, eps, qw, kw, cos_sin, pos[:0], 2 * nq, [], False, kc, None, slots)\n"
    )
    # Wrong weight dtype / cos_sin shape / unaligned qkv slice must fail CHECK
    _assert_check_aborts(
        setup
        + "torch.ops.xllm_ops.fused_qk_norm_partial_mrope_fp8(qkv, nq, nkv, hd, rdim, eps, qw.float(), kw, cos_sin, pos, 2 * nq, [], False, None, None, None)\n"
    )
    _assert_check_aborts(
        setup
        + "torch.ops.xllm_ops.fused_qk_norm_partial_mrope_fp8(qkv, nq, nkv, hd, rdim, eps, qw, kw, cos_sin[:, : rdim // 2], pos, 2 * nq, [], False, None, None, None)\n"
    )
    _assert_check_aborts(
        setup
        + "flat = torch.randn(t * cols + 16, dtype=torch.bfloat16, device=dev); qkv_u = flat[1 : 1 + t * cols].view(t, cols); torch.ops.xllm_ops.fused_qk_norm_partial_mrope_fp8(qkv_u, nq, nkv, hd, rdim, eps, qw, kw, cos_sin, pos, 2 * nq, [], False, None, None, None)\n"
    )

    # _can_use_fp8_kv_path checks 16B alignment and cos_sin_cache shape
    dev = torch.device("musa", 0)
    t, nq, nkv, hd, rdim = 4, 12, 2, 256, 64
    cols = (2 * nq + 2 * nkv) * hd
    qkv = torch.randn(t, cols, dtype=torch.bfloat16, device=dev)
    pos = torch.arange(t, dtype=torch.int64, device=dev)
    kc = torch.zeros(2, 64, nkv, hd, dtype=torch.float8_e4m3fn, device=dev)
    vc = torch.zeros_like(kc)
    slots = torch.arange(t, dtype=torch.int32, device=dev)
    flat_qkv = torch.randn(t * cols + 16, dtype=torch.bfloat16, device=dev)
    qkv_unaligned = flat_qkv[1 : 1 + t * cols].view(t, cols)
    assert qkv_unaligned.is_contiguous() and qkv_unaligned.data_ptr() % 16 != 0

    cfg = Qwen3_5Config.from_dict(
        {
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 1,
            "num_attention_heads": nq,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "vocab_size": 1024,
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000.0,
            "tp_size": 1,
            "tp_rank": 0,
            "dp_size": 1,
            "dp_rank": 0,
            "layer_types": ["full_attention"],
        }
    )
    rotary = PartialRotaryEmbedding(hd, rdim, 32, 10000000.0, torch.bfloat16, dev)
    attn = Qwen3_5Attention(cfg, 0, torch.bfloat16, dev, rotary)
    meta = PagedAttentionMetadata(
        caches={0: (kc, vc)},
        slot_mapping=slots,
        block_table=torch.zeros(1, 1, dtype=torch.int32, device=dev),
        kv_seq_lens=torch.tensor([t], dtype=torch.int32, device=dev),
        cu_seqlens=torch.tensor([0, t], dtype=torch.int32, device=dev),
        query_lengths=(t,),
        kv_lengths=(t,),
        max_query_len=t,
        max_seq_len=t,
        is_prefill=True,
        is_graph=False,
    )
    assert attn._can_use_fp8_kv_path(qkv, pos, meta, kc, vc, True)
    assert not attn._can_use_fp8_kv_path(qkv_unaligned, pos, meta, kc, vc, True)
    flat_kc = torch.zeros(kc.numel() + 16, dtype=torch.uint8, device=dev)
    kc_unaligned = flat_kc[1 : 1 + kc.numel()].view(torch.float8_e4m3fn).view_as(kc)
    assert not attn._can_use_fp8_kv_path(qkv, pos, meta, kc_unaligned, vc, True)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_fp8_skinny_gemm_device_validation() -> None:
    """Verify fp8_skinny_gemm rejects CPU/cross-device tensors and checks target device props."""
    dev0 = torch.device("musa", 0)
    a = (torch.randn(2, 5120, dtype=torch.bfloat16, device=dev0) * 0.1).to(torch.float8_e4m3fn)
    b = (torch.randn(65536, 5120, dtype=torch.bfloat16, device=dev0) * 0.1).to(torch.float8_e4m3fn)
    a_s = torch.ones(2, 40, dtype=torch.float32, device=dev0)
    b_s = torch.ones(512, 40, dtype=torch.float32, device=dev0)
    out = torch.empty(2, 65536, dtype=torch.bfloat16, device=dev0)

    with pytest.raises(NotImplementedError):
        torch.ops.xllm_ops.fp8_skinny_gemm(a.cpu(), b.cpu(), a_s.cpu(), b_s.cpu(), out.cpu())

    setup = (
        "dev0 = torch.device('musa', 0)\n"
        "a = torch.zeros(2, 5120, dtype=torch.float8_e4m3fn, device=dev0)\n"
        "b = torch.zeros(65536, 5120, dtype=torch.float8_e4m3fn, device=dev0)\n"
        "a_s = torch.ones(2, 40, dtype=torch.float32, device=dev0)\n"
        "b_s = torch.ones(512, 40, dtype=torch.float32, device=dev0)\n"
        "out = torch.empty(2, 65536, dtype=torch.bfloat16, device=dev0)\n"
    )
    _assert_check_aborts(setup + "torch.ops.xllm_ops.fp8_skinny_gemm(a, b.cpu(), a_s, b_s, out)\n")

    if torch.musa.device_count() >= 2:
        dev1 = torch.device("musa", 1)
        _assert_check_aborts(
            setup + "dev1 = torch.device('musa', 1); torch.ops.xllm_ops.fp8_skinny_gemm(a, b.to(dev1), a_s, b_s, out)\n"
        )
        out1 = torch.empty_like(out, device=dev1)
        torch.ops.xllm_ops.fp8_skinny_gemm(a.to(dev1), b.to(dev1), a_s.to(dev1), b_s.to(dev1), out1)
        assert torch.isfinite(out1).all()


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_musa_reshape_paged_cache_scalar_fallback_fp8_saturation() -> None:
    """Verify MUSA scalar reshape_paged_cache fallback saturates >=464/Inf to +-448 and preserves NaN."""
    dev = torch.device("musa", 0)
    # n = 1 * 6 = 6 (not divisible by 4) forces scalar reshape_paged_cache_kernel fallback
    k_cache = torch.zeros((2, 4, 1, 6), dtype=torch.float8_e4m3fn, device=dev)
    v_cache = torch.zeros((2, 4, 1, 6), dtype=torch.float8_e4m3fn, device=dev)
    keys = torch.tensor(
        [
            [[1000.0, -1000.0, 464.0, -464.0, float("inf"), float("-inf")]],
            [[float("nan"), 1.5, 0.0, -0.5, 448.0, -448.0]],
        ],
        dtype=torch.bfloat16,
        device=dev,
    )
    values = keys.clone()
    slots = torch.tensor([1, 5], dtype=torch.int32, device=dev)
    torch.ops.xllm_ops.reshape_paged_cache(slots, keys, values, k_cache, v_cache)

    row0 = k_cache[0, 1, 0].cpu().float()
    row1 = k_cache[1, 1, 0].cpu().float()
    assert row0.tolist() == [448.0, -448.0, 448.0, -448.0, 448.0, -448.0]
    assert torch.isnan(row1[0]).item()
    assert row1[1:].tolist() == [1.5, 0.0, -0.5, 448.0, -448.0]


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_tp_all_reduce_norm_quant_validation() -> None:
    """Verify tp_all_reduce_gemma_rms_norm_quant_out validates tensor dtypes and 8B output_q alignment."""
    setup = (
        "dev = torch.device('musa', 0)\n"
        "rows, hidden = 2, 128\n"
        "inp = torch.zeros(rows, hidden, dtype=torch.bfloat16, device=dev)\n"
        "res = torch.zeros_like(inp)\n"
        "res_out = torch.zeros_like(inp)\n"
        "oq = torch.zeros(rows, hidden, dtype=torch.float8_e4m3fn, device=dev)\n"
        "os_ = torch.zeros(rows, hidden // 128, dtype=torch.float32, device=dev)\n"
        "w = torch.zeros(hidden, dtype=torch.bfloat16, device=dev)\n"
        "ptrs = torch.zeros(2, dtype=torch.int64, device='cpu')\n"
    )
    # Wrong output_q dtype
    _assert_check_aborts(
        setup
        + "torch.ops.xllm_ops.tp_all_reduce_gemma_rms_norm_quant_out(ptrs, ptrs, ptrs, inp, res, res_out, inp.clone(), os_, None, w, 0, 0, 2, 1e-6, False)\n"
    )
    # Wrong output_s dtype
    _assert_check_aborts(
        setup
        + "torch.ops.xllm_ops.tp_all_reduce_gemma_rms_norm_quant_out(ptrs, ptrs, ptrs, inp, res, res_out, oq, inp[:, :1].clone(), None, w, 0, 0, 2, 1e-6, False)\n"
    )
    # Unaligned output_q (< 8B)
    _assert_check_aborts(
        setup
        + "flat = torch.zeros(rows * hidden + 16, dtype=torch.uint8, device=dev); oq_u = flat[1 : 1 + rows * hidden].view(torch.float8_e4m3fn).view(rows, hidden); assert oq_u.data_ptr() % 8 != 0; torch.ops.xllm_ops.tp_all_reduce_gemma_rms_norm_quant_out(ptrs, ptrs, ptrs, inp, res, res_out, oq_u, os_, None, w, 0, 0, 2, 1e-6, False)\n"
    )


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_qwen38_fp8_quant_block_gemm_and_native_gdn_prefill() -> None:
    from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import _quantize_kernel
    from xllm.python_v2.platforms.musa.ops.tilelang.gated_delta_net import chunk_gated_delta_rule

    dev = torch.device("musa", 0)
    torch.manual_seed(1234)

    # 1) per_token_group_quant_fp8 matches TileLang fallback (including all-zero row clamp=1e-10).
    x = torch.randn(17, 256, dtype=torch.bfloat16, device=dev)
    x[0].zero_()
    q_op, s_op = torch.ops.xllm_ops.per_token_group_quant_fp8(x, 128)
    q_ref = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s_ref = torch.empty((x.shape[0], x.shape[1] // 128), dtype=torch.float32, device=dev)
    _quantize_kernel(256, vector_width=4)(x, q_ref, s_ref)
    torch.testing.assert_close(q_op.view(torch.uint8), q_ref.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(s_op, s_ref, rtol=0, atol=0)
    assert torch.all(s_op[0] == 1e-10)

    # 2) fp8_block_gemm_nt matches dequantized FP32 matmul reference (128x128 block weight scales).
    m, k, n = 16, 256, 128
    a = torch.randn(m, k, dtype=torch.bfloat16, device=dev)
    b = torch.randn(n, k, dtype=torch.bfloat16, device=dev)
    aq, as_ = torch.ops.xllm_ops.per_token_group_quant_fp8(a, 128)
    b_blocks = b.float().view(n // 128, 128, k // 128, 128).permute(0, 2, 1, 3)
    bs_ = (b_blocks.abs().amax(dim=(-2, -1)) / 448.0).clamp_min(1e-10).contiguous()
    bq = (
        (b_blocks / bs_.unsqueeze(-1).unsqueeze(-1))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .permute(0, 2, 1, 3)
        .reshape(n, k)
        .contiguous()
    )
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    # muDNN v3110 lacks EQ for FP8_E4M3, so opcheck fails comparing cloned FP8 inputs;
    # verify schema alias annotations, output storage reuse, and input immutability directly.
    schema = torch.ops.xllm_ops.fp8_block_gemm_nt.default._schema
    assert schema.arguments[-1].alias_info is not None and schema.arguments[-1].alias_info.is_write
    assert schema.returns[0].alias_info is not None and schema.returns[0].alias_info.is_write
    assert schema.arguments[-1].alias_info.before_set == schema.returns[0].alias_info.before_set
    aq_snap, bq_snap = aq.view(torch.uint8).clone(), bq.view(torch.uint8).clone()
    as_snap, bs_snap = as_.clone(), bs_.clone()
    res = torch.ops.xllm_ops.fp8_block_gemm_nt(aq, as_, bq, bs_, out)
    assert res.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()
    assert torch.equal(aq.view(torch.uint8), aq_snap) and torch.equal(bq.view(torch.uint8), bq_snap)
    assert torch.equal(as_, as_snap) and torch.equal(bs_, bs_snap)
    a_deq = (aq.float().view(m, k // 128, 128) * as_.unsqueeze(-1)).reshape(m, k)
    b_deq = (bq.float().view(n // 128, 128, k // 128, 128) * bs_.unsqueeze(1).unsqueeze(-1)).reshape(n, k)
    ref = (a_deq @ b_deq.t()).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    # 3) musa_gdn_prefill (cold & warm with direct final_state_out).
    tokens, hq, hv, d = 96, 4, 12, 128
    q = torch.randn(tokens, hq, d, dtype=torch.bfloat16, device=dev)
    k = torch.randn(tokens, hq, d, dtype=torch.bfloat16, device=dev)
    q = q / (q.float().norm(dim=-1, keepdim=True) + 1e-6).to(torch.bfloat16)
    k = k / (k.float().norm(dim=-1, keepdim=True) + 1e-6).to(torch.bfloat16)
    v = torch.randn(tokens, hv, d, dtype=torch.bfloat16, device=dev) * 0.2
    g = -torch.rand(tokens, hv, dtype=torch.float32, device=dev) * 0.1
    beta = torch.rand(tokens, hv, dtype=torch.float32, device=dev) * 0.2
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=dev)
    cu_host = [0, tokens]

    torch.library.opcheck(
        torch.ops.xllm_ops.musa_gdn_prefill,
        (q, k, v, g, beta, None, None, cu, cu_host, True, None),
        test_utils=("test_schema",),
    )
    out_cold, final_cold = torch.ops.xllm_ops.musa_gdn_prefill(q, k, v, g, beta, None, None, cu, cu_host, True, None)
    zero_state = torch.zeros((1, hv, d, d), dtype=torch.float32, device=dev)
    ref_cold, ref_final_cold = chunk_gated_delta_rule(q, k, v, g, beta, zero_state, cu, qk_normalized=True)
    assert torch.isfinite(out_cold).all() and torch.isfinite(final_cold).all()
    torch.testing.assert_close(out_cold, ref_cold, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(final_cold, ref_final_cold.float(), rtol=2e-2, atol=2e-2)

    init_state = torch.randn(1, hv, d, d, dtype=torch.float32, device=dev) * 0.05
    valid = torch.tensor([True], dtype=torch.bool, device=dev)
    direct_out = torch.empty_like(init_state)
    torch.library.opcheck(
        torch.ops.xllm_ops.musa_gdn_prefill,
        (q, k, v, g, beta, init_state, valid, cu, cu_host, True, direct_out),
        test_utils=("test_schema",),
    )
    out_warm, final_warm = torch.ops.xllm_ops.musa_gdn_prefill(
        q, k, v, g, beta, init_state, valid, cu, cu_host, True, direct_out
    )
    ref_warm, ref_final_warm = chunk_gated_delta_rule(q, k, v, g, beta, init_state, cu, qk_normalized=True)
    assert final_warm.data_ptr() == direct_out.data_ptr()
    assert torch.isfinite(out_warm).all() and torch.isfinite(direct_out).all()
    torch.testing.assert_close(out_warm, ref_warm, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(direct_out, ref_final_warm.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_qwen4_gdn_packed_tail_matches_single_request() -> None:
    # Appending even two zero gates to the final request can change its
    # recurrent state while leaving the visible prefill output identical.
    device = torch.device("musa", 0)
    rng = torch.Generator().manual_seed(127)
    length, hq, hv, dim = 31, 16, 32, 128
    q = torch.nn.functional.normalize(torch.randn(length, hq, dim, generator=rng), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(length, hq, dim, generator=rng), dim=-1)
    v = torch.randn(length, hv, dim, generator=rng)
    g = -torch.rand(length, hv, generator=rng) * 0.3
    beta = torch.rand(length, hv, generator=rng)
    initial = torch.randn(1, hv, dim, dim, generator=rng)
    inputs = (q.bfloat16(), k.bfloat16(), v.bfloat16(), g, beta, initial)

    def prefill(batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        offsets = [i * length for i in range(batch + 1)]
        cu = torch.tensor(offsets, dtype=torch.int32, device=device)
        packed = [torch.cat([x] * batch).to(device) for x in inputs]
        return torch.ops.xllm_ops.musa_gdn_prefill(*packed, None, cu, offsets, True, None)

    output, state = prefill(1)
    for batch in (2, 3):
        actual, final = prefill(batch)
        torch.testing.assert_close(actual, torch.cat([output] * batch), rtol=0, atol=0)
        torch.testing.assert_close(final, torch.cat([state] * batch), rtol=0, atol=0)


def _gdn_prefill_inputs(
    tokens: int, key_heads: int, value_heads: int, dim: int, device: torch.device
) -> tuple[torch.Tensor, ...]:
    query = torch.randn(tokens, key_heads, dim, dtype=torch.bfloat16, device=device)
    key = torch.randn_like(query)
    query = query / (query.float().norm(dim=-1, keepdim=True) + 1e-6).to(torch.bfloat16)
    key = key / (key.float().norm(dim=-1, keepdim=True) + 1e-6).to(torch.bfloat16)
    value = torch.randn(tokens, value_heads, dim, dtype=torch.bfloat16, device=device) * 0.2
    gate = -torch.rand(tokens, value_heads, dtype=torch.float32, device=device) * 0.1
    beta = torch.rand(tokens, value_heads, dtype=torch.float32, device=device) * 0.2
    return query, key, value, gate, beta


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_musa_gdn_prefill_empty_seq_and_packed_varlen() -> None:
    from xllm.python_v2.platforms.musa.ops.tilelang.gated_delta_net import chunk_gated_delta_rule

    dev = torch.device("musa", 0)
    torch.manual_seed(4321)
    hq, hv, d = 4, 12, 128

    # 1) Empty sequence (cu_seqlens_host=[0, 0]) with and without initial_state / final_state_out.
    q_empty = torch.empty((0, hq, d), dtype=torch.bfloat16, device=dev)
    k_empty = torch.empty((0, hq, d), dtype=torch.bfloat16, device=dev)
    v_empty = torch.empty((0, hv, d), dtype=torch.bfloat16, device=dev)
    g_empty = torch.empty((0, hv), dtype=torch.float32, device=dev)
    beta_empty = torch.empty((0, hv), dtype=torch.float32, device=dev)
    cu_empty = torch.tensor([0, 0], dtype=torch.int32, device=dev)
    cu_empty_host = [0, 0]
    init_state = torch.randn((1, hv, d, d), dtype=torch.float32, device=dev)

    out0, final0 = torch.ops.xllm_ops.musa_gdn_prefill(
        q_empty, k_empty, v_empty, g_empty, beta_empty, None, None, cu_empty, cu_empty_host, True, None
    )
    assert out0.shape == (0, hv, d) and final0.shape == (1, hv, d, d)
    assert torch.count_nonzero(final0).item() == 0

    torch.library.opcheck(
        torch.ops.xllm_ops.musa_gdn_prefill,
        (q_empty, k_empty, v_empty, g_empty, beta_empty, init_state, None, cu_empty, cu_empty_host, True, None),
        test_utils=("test_schema",),
    )
    out1, final1 = torch.ops.xllm_ops.musa_gdn_prefill(
        q_empty, k_empty, v_empty, g_empty, beta_empty, init_state, None, cu_empty, cu_empty_host, True, None
    )
    assert out1.shape == (0, hv, d)
    assert final1.untyped_storage().data_ptr() != init_state.untyped_storage().data_ptr()
    torch.testing.assert_close(final1, init_state, rtol=0, atol=0)

    dirty_zero = torch.full((1, hv, d, d), 7.0, dtype=torch.float32, device=dev)
    _, final2 = torch.ops.xllm_ops.musa_gdn_prefill(
        q_empty, k_empty, v_empty, g_empty, beta_empty, None, None, cu_empty, cu_empty_host, True, dirty_zero
    )
    assert final2.data_ptr() == dirty_zero.data_ptr()
    assert torch.count_nonzero(dirty_zero).item() == 0

    dirty_init = torch.full((1, hv, d, d), -5.0, dtype=torch.float32, device=dev)
    torch.library.opcheck(
        torch.ops.xllm_ops.musa_gdn_prefill,
        (q_empty, k_empty, v_empty, g_empty, beta_empty, init_state, None, cu_empty, cu_empty_host, True, dirty_init),
        test_utils=("test_schema",),
    )
    _, final3 = torch.ops.xllm_ops.musa_gdn_prefill(
        q_empty, k_empty, v_empty, g_empty, beta_empty, init_state, None, cu_empty, cu_empty_host, True, dirty_init
    )
    assert final3.data_ptr() == dirty_init.data_ptr()
    torch.testing.assert_close(dirty_init, init_state, rtol=0, atol=0)

    # Multi-seq empty batch with mixed has_initial_state mask [True, False].
    cu_empty2 = torch.tensor([0, 0, 0], dtype=torch.int32, device=dev)
    cu_empty2_host = [0, 0, 0]
    init2 = torch.empty((2, hv, d, d), dtype=torch.float32, device=dev)
    init2[0].fill_(1.0)
    init2[1].fill_(7.0)
    mask2 = torch.tensor([True, False], dtype=torch.bool, device=dev)

    torch.library.opcheck(
        torch.ops.xllm_ops.musa_gdn_prefill,
        (q_empty, k_empty, v_empty, g_empty, beta_empty, init2, mask2, cu_empty2, cu_empty2_host, True, None),
        test_utils=("test_schema",),
    )
    _, final_m0 = torch.ops.xllm_ops.musa_gdn_prefill(
        q_empty, k_empty, v_empty, g_empty, beta_empty, init2, mask2, cu_empty2, cu_empty2_host, True, None
    )
    assert final_m0.untyped_storage().data_ptr() != init2.untyped_storage().data_ptr()
    assert torch.all(final_m0[0] == 1.0)
    assert torch.all(final_m0[1] == 0.0)
    assert torch.all(init2[1] == 7.0)

    dirty2 = torch.full((2, hv, d, d), -3.0, dtype=torch.float32, device=dev)
    torch.library.opcheck(
        torch.ops.xllm_ops.musa_gdn_prefill,
        (q_empty, k_empty, v_empty, g_empty, beta_empty, init2, mask2, cu_empty2, cu_empty2_host, True, dirty2),
        test_utils=("test_schema",),
    )
    _, final_m1 = torch.ops.xllm_ops.musa_gdn_prefill(
        q_empty, k_empty, v_empty, g_empty, beta_empty, init2, mask2, cu_empty2, cu_empty2_host, True, dirty2
    )
    assert final_m1.data_ptr() == dirty2.data_ptr()
    assert torch.all(dirty2[0] == 1.0)
    assert torch.all(dirty2[1] == 0.0)
    assert torch.all(init2[1] == 7.0)

    boundaries = [0, 31, 96]
    inputs = _gdn_prefill_inputs(boundaries[-1], hq, hv, d, dev)
    offsets = torch.tensor(boundaries, dtype=torch.int32, device=dev)
    out, final = torch.ops.xllm_ops.musa_gdn_prefill(*inputs, None, None, offsets, boundaries, True, None)
    zero_state = torch.zeros((2, hv, d, d), dtype=torch.float32, device=dev)
    ref_out, ref_final = chunk_gated_delta_rule(*inputs, zero_state, offsets, qk_normalized=True)
    assert torch.isfinite(out).all() and torch.isfinite(final).all()
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(final, ref_final.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_musa_gdn_prefill_determinism_kkt_disabled_and_gemma_norm_floor() -> None:
    import subprocess
    import sys

    import tilelang  # noqa: F401

    from xllm.python_v2.platforms.musa.ops.tilelang.gated_delta_net import chunk_gated_delta_rule

    dev = torch.device("musa", 0)
    torch.manual_seed(2026)
    hq, hv, d = 4, 12, 128

    # 1) Determinism (10x repeat) + parity vs synced Python reference for fixed and packed varlen.
    for cu_host in ([0, 96], [0, 64, 160]):
        total = cu_host[-1]
        num_seqs = len(cu_host) - 1
        inputs = _gdn_prefill_inputs(total, hq, hv, d, dev)
        cu = torch.tensor(cu_host, dtype=torch.int32, device=dev)
        init_state = torch.randn((num_seqs, hv, d, d), dtype=torch.float32, device=dev) * 0.05
        valid = torch.ones((num_seqs,), dtype=torch.bool, device=dev)

        first_out, first_final = torch.ops.xllm_ops.musa_gdn_prefill(
            *inputs, init_state, valid, cu, cu_host, True, None
        )
        if num_seqs > 1:
            start = cu_host[-2]
            tail = slice(start, total)
            boundaries = [0, total - start]
            tail_inputs = [tensor[tail] for tensor in inputs]
            tail_out, tail_final = torch.ops.xllm_ops.musa_gdn_prefill(
                *tail_inputs, init_state[-1:], valid[-1:], cu.new_tensor(boundaries), boundaries, True, None
            )
            torch.testing.assert_close(first_out[tail], tail_out, rtol=0, atol=0)
            torch.testing.assert_close(first_final[-1:], tail_final, rtol=0, atol=0)
        for _ in range(9):
            rep_out, rep_final = torch.ops.xllm_ops.musa_gdn_prefill(
                *inputs, init_state, valid, cu, cu_host, True, None
            )
            torch.testing.assert_close(rep_out, first_out, rtol=0, atol=0)
            torch.testing.assert_close(rep_final, first_final, rtol=0, atol=0)

        ref_out, ref_final = chunk_gated_delta_rule(*inputs, init_state, cu, qk_normalized=True)
        torch.testing.assert_close(first_out, ref_out, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(first_final, ref_final.float(), rtol=2e-2, atol=2e-2)

    # 2) XLLM_MATE_KKT=0 in subprocess: supported op returns False and multi-seq GDN prefill uses Python path.
    child = """
from types import SimpleNamespace
import torch, torch_musa, xllm_export
from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadata, GdnStateCache
from xllm.python_v2.platforms.musa.ops.attention.gdn import Qwen3_5GatedDeltaNet

assert torch.ops.xllm_ops.musa_gdn_prefill_supported(4, 12) is False
dev = torch.device("musa", 0)
torch.manual_seed(7)
cfg = SimpleNamespace(
    hidden_size=128,
    tp_size=1,
    linear_num_key_heads=4,
    linear_num_value_heads=12,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    rms_norm_eps=1e-6,
    weight_quant_method="none",
)
mod = Qwen3_5GatedDeltaNet(cfg, layer_id=0, dtype=torch.bfloat16, device=dev)
with torch.no_grad():
    mod.A_log.zero_()
    mod.dt_bias.zero_()
    mod.in_proj.weight.normal_(0.0, 0.02)
    mod.out_proj.weight.normal_(0.0, 0.02)
    mod.norm_weight.fill_(1.0)
    mod.conv1d_weight.normal_(0.0, 0.02)
conv = torch.zeros((4, 3, mod.conv_dim), dtype=torch.bfloat16, device=dev)
ssm = torch.zeros((4, 12, 128, 128), dtype=torch.float32, device=dev)
slots = torch.tensor([1, 2], dtype=torch.int32, device=dev)
cu = torch.tensor([0, 64, 128], dtype=torch.int32, device=dev)
meta = GdnMetadata(
    state_caches={0: GdnStateCache(conv, ssm, checkpoint_stride=1)},
    read_state_indices=slots,
    write_state_indices=slots,
    has_initial_state=torch.tensor([False, False], dtype=torch.bool, device=dev),
    cu_seqlens=cu,
    is_prefill=True,
    read_state_ids_host_values=(1, 2),
    write_state_ids_host_values=(1, 2),
    cu_seqlens_host=(0, 64, 128),
    validity_host_values=(False, False),
)
hidden = torch.randn((128, 128), dtype=torch.bfloat16, device=dev)
with torch.no_grad(), set_forward_context(ForwardContext({GdnMetadata: meta})):
    out = mod(hidden)
assert out.shape == (128, 128) and torch.isfinite(out).all()
"""
    env = os.environ.copy()
    env["XLLM_MATE_KKT"] = "0"
    proc = subprocess.run([sys.executable, "-c", child], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"XLLM_MATE_KKT=0 test failed: stdout={proc.stdout}\nstderr={proc.stderr}"

    # 3) Gemma RMSNorm FP8 amax floor parity between native .cu (rows=127) and AOT TileLang (rows=128/129).
    hidden = 5120
    weight = torch.zeros((hidden,), dtype=torch.bfloat16, device=dev)
    base_x = torch.randn((129, hidden), dtype=torch.bfloat16, device=dev)
    # Row 1: group 0 tiny (~1e-10 after norm since rest of row keeps rms ~ 1.0).
    base_x[1, 128:] = 1.0
    base_x[1, :128] = 1e-10
    # Row 2: group 0 all-zero.
    base_x[2, 128:] = 1.0
    base_x[2, :128] = 0.0

    ref_q, ref_s, _ = torch.ops.xllm_ops.gemma_rms_norm_fp8(base_x[:127].contiguous(), weight, 1e-6, None, False)
    ref_deq = (ref_q[:3].float().view(3, hidden // 128, 128) * ref_s[:3].unsqueeze(-1)).view(3, hidden)
    assert ref_s[1, 0].item() > 0.0
    assert torch.all(ref_q[1, :128].float().abs() > 0.0)
    assert torch.all(ref_q[2, :128].float() == 0.0)

    for rows in (128, 129):
        q_aot, s_aot, _ = torch.ops.xllm_ops.gemma_rms_norm_fp8(base_x[:rows].contiguous(), weight, 1e-6, None, False)
        aot_deq = (q_aot[:3].float().view(3, hidden // 128, 128) * s_aot[:3].unsqueeze(-1)).view(3, hidden)
        torch.testing.assert_close(s_aot[:3], ref_s[:3], rtol=1e-3, atol=1e-13)
        torch.testing.assert_close(q_aot[1, :128].view(torch.uint8), ref_q[1, :128].view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(q_aot[2, :128].view(torch.uint8), ref_q[2, :128].view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(aot_deq[1:], ref_deq[1:], rtol=1e-3, atol=1e-13)
        assert (aot_deq[0] - ref_deq[0]).abs().mean().item() < 1e-3
        torch.testing.assert_close(aot_deq[0], ref_deq[0], rtol=0.13, atol=0.25)
        assert torch.all(q_aot[1, :128].float().abs() > 0.0)
        assert torch.all(q_aot[2, :128].float() == 0.0)


def _has_musa_aot_toolchain() -> bool:
    import importlib.metadata
    import shutil

    try:
        importlib.metadata.distribution("tilelang-musa")
    except importlib.metadata.PackageNotFoundError:
        return False
    musa_home = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
    return (musa_home / "bin" / "mcc").is_file() or shutil.which("mcc") is not None


@pytest.mark.skipif(not _has_musa_aot_toolchain(), reason="MUSA AOT toolchain (tilelang-musa + mcc) required")
def test_gemma_rmsnorm_fp8_aot_compiles_mp31_without_visible_gpu(tmp_path: Path) -> None:
    import json
    import subprocess
    import sys

    child = """
import json, os, sys
from pathlib import Path
from xllm.core.kernels.musa.aot_builders.build_mate_gemma_rmsnorm_fp8 import build_gemma_rmsnorm_fp8_kernel

out_so = Path(sys.argv[1])
kernel = build_gemma_rmsnorm_fp8_kernel(hidden_size=5120, has_residual=False, write_normed=False)
libpath = getattr(kernel.adapter, "libpath", None)
if libpath is None:
    kernel.adapter.get_exportable_executable().export_library(str(out_so))
    data = out_so.read_bytes()
else:
    data = Path(libpath).read_bytes()
assert b"mp_31" in data, "Expected mp_31 marker in compiled Gemma RMSNorm FP8 library"
assert b"mp_22" not in data, "Unexpected mp_22 marker in compiled Gemma RMSNorm FP8 library"
"""
    env = os.environ.copy()
    env["MUSA_VISIBLE_DEVICES"] = "-1"
    env["TILELANG_CACHE_DIR"] = str(tmp_path / "cache")
    env["TILELANG_DEFAULT_TARGET"] = json.dumps(
        {"kind": "musa", "arch": "mp_31", "thread_warp_size": 32, "max_num_threads": 1024}
    )
    proc = subprocess.run(
        [sys.executable, "-c", child, str(tmp_path / "gemma.so")],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Offline MP31 compile failed: stdout={proc.stdout}\nstderr={proc.stderr}"


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_musa_gdn_prefill_state_handoff_with_concurrent_launches() -> None:
    from xllm.python_v2.platforms.musa.ops.tilelang.gated_delta_net import _prefill_kernel

    dev = torch.device("musa", 0)
    tokens = 12288
    q = torch.zeros(1, tokens, 16, 128, dtype=torch.bfloat16, device=dev)
    q[..., 0] = 1
    k = q.clone()
    v = torch.zeros(1, tokens, 32, 128, dtype=q.dtype, device=dev)
    v[:, 64:] = 16
    g = torch.zeros(1, tokens, 32, dtype=torch.float32, device=dev)
    beta = torch.ones_like(g)
    initial = torch.zeros(1, 32, 128, 128, dtype=torch.float32, device=dev)
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=dev)

    # Unit keys, beta=1 and no decay replace the state with V at each
    # token. Reading chunk 0's state in chunk 2 doubles the expected output.
    # The inverse of the unit lower triangle is the first difference.
    tile = torch.eye(64, device=dev) - torch.diag(torch.ones(63, device=dev), diagonal=-1)
    a = tile.bfloat16().view(1, 1, 64, 1, 64).expand(1, tokens // 64, 64, 32, 64).reshape(1, tokens, 32, 64)
    output = torch.empty_like(v)
    final = torch.empty_like(initial)
    kernel = _prefill_kernel(32, 16, 128, 128, q.dtype, g.dtype, initial.dtype)
    other = torch.musa.Stream(device=dev)
    samples = []
    with torch.musa.stream(other):
        scratch = torch.empty_like(v)
    torch.musa.synchronize()
    for _ in range(32):
        kernel(q, k, v, a, g, beta, initial, cu, output, final, cu, cu)
        with torch.musa.stream(other):
            for value in range(24):
                scratch.fill_(value)
        samples.append(output[0, 128].clone())
        torch.musa.current_stream().synchronize()
    other.synchronize()
    actual = torch.stack(samples)
    torch.testing.assert_close(actual, torch.full_like(actual, 16 / math.sqrt(128)), rtol=0, atol=0)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_musa_gdn_prefill_mask_clears_nan_inf_initial_state() -> None:
    import tilelang  # noqa: F401

    from xllm.python_v2.platforms.musa.ops.tilelang.gated_delta_net import chunk_gated_delta_rule

    dev = torch.device("musa", 0)
    torch.manual_seed(2027)
    # (16, 32) has no masked kernel variant, so both padded and varlen hit the non-masked mask fallback.
    hq, hv, d = 16, 32, 128

    def _make_inputs(cu_host: list[int]):
        total = cu_host[-1]
        q = torch.randn(total, hq, d, dtype=torch.bfloat16, device=dev)
        k = torch.randn(total, hq, d, dtype=torch.bfloat16, device=dev)
        q = q / (q.float().norm(dim=-1, keepdim=True) + 1e-6).to(torch.bfloat16)
        k = k / (k.float().norm(dim=-1, keepdim=True) + 1e-6).to(torch.bfloat16)
        v = torch.randn(total, hv, d, dtype=torch.bfloat16, device=dev) * 0.2
        g = -torch.rand(total, hv, dtype=torch.float32, device=dev) * 0.1
        beta = torch.rand(total, hv, dtype=torch.float32, device=dev) * 0.2
        cu = torch.tensor(cu_host, dtype=torch.int32, device=dev)
        return q, k, v, g, beta, cu

    # 1) Padded single-seq path: mask=[False] with NaN / +Inf / -Inf initial_state.
    cu_host_1 = [0, 96]
    q, k, v, g, beta, cu = _make_inputs(cu_host_1)
    bad_init_1 = torch.full((1, hv, d, d), float("nan"), dtype=torch.float32, device=dev)
    bad_init_1[..., 0] = float("inf")
    bad_init_1[..., 1] = float("-inf")
    mask_1 = torch.tensor([False], dtype=torch.bool, device=dev)
    out_1, final_1 = torch.ops.xllm_ops.musa_gdn_prefill(
        q, k, v, g, beta, bad_init_1, mask_1, cu, cu_host_1, True, None
    )
    zero_1 = torch.zeros_like(bad_init_1)
    ref_out_1, ref_final_1 = chunk_gated_delta_rule(q, k, v, g, beta, zero_1, cu, qk_normalized=True)
    assert torch.isfinite(out_1).all() and torch.isfinite(final_1).all()
    assert torch.isnan(bad_init_1[..., 2]).all()
    torch.testing.assert_close(out_1, ref_out_1, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(final_1, ref_final_1.float(), rtol=2e-2, atol=2e-2)

    # 2) Varlen multi-seq path: mask=[True, False] with finite row 0 and NaN / +Inf row 1.
    cu_host_2 = [0, 64, 160]
    q, k, v, g, beta, cu = _make_inputs(cu_host_2)
    row0 = torch.randn((1, hv, d, d), dtype=torch.float32, device=dev) * 0.05
    bad_init_2 = torch.empty((2, hv, d, d), dtype=torch.float32, device=dev)
    bad_init_2[0].copy_(row0[0])
    bad_init_2[1].fill_(float("nan"))
    bad_init_2[1, ..., 0] = float("inf")
    mask_2 = torch.tensor([True, False], dtype=torch.bool, device=dev)
    stream = torch.musa.Stream(device=dev)
    stream.wait_stream(torch.musa.current_stream(dev))
    with torch.musa.stream(stream):
        bad_init_2 = bad_init_2.clone()
        out_2, final_2 = torch.ops.xllm_ops.musa_gdn_prefill(
            q, k, v, g, beta, bad_init_2, mask_2, cu, cu_host_2, True, None
        )
        out_2, final_2 = out_2.clone(), final_2.clone()
    torch.musa.current_stream(dev).wait_stream(stream)
    ref_init_2 = torch.cat([row0, torch.zeros_like(row0)], dim=0)
    ref_out_2, ref_final_2 = chunk_gated_delta_rule(q, k, v, g, beta, ref_init_2, cu, qk_normalized=True)
    assert torch.isfinite(out_2).all() and torch.isfinite(final_2).all()
    assert torch.isnan(bad_init_2[1, ..., 2]).all()
    torch.testing.assert_close(out_2, ref_out_2, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(final_2, ref_final_2.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_gdn_update_verify_metadata_ckpt_write_and_mtp_verify_ckpt() -> None:
    from xllm.python_v2.platforms.musa.ops.tilelang.gated_delta_net import (
        gated_delta_rule_spec_verify,
    )
    from xllm.python_v2.platforms.musa.ops.tilelang.gdn_state import (
        publish_gdn_verify_checkpoints,
    )

    device = torch.device("musa", 0)
    width = 4
    # 1) Verify gdn_update_verify_metadata writes optional out_ckpt_write including padding rows.
    src_read = torch.tensor([0, 2, -1], dtype=torch.int32, device=device)
    src_write = torch.tensor([3, 1, -1], dtype=torch.int32, device=device)
    src_acc = torch.tensor([1, 3, 2], dtype=torch.int32, device=device)
    cap = 5
    out_read = torch.empty(cap, dtype=torch.int32, device=device)
    out_write = torch.empty(cap, dtype=torch.int32, device=device)
    out_init = torch.empty(cap, dtype=torch.bool, device=device)
    out_ckpt_read = torch.empty(cap, dtype=torch.int32, device=device)
    out_conv_i64 = torch.empty(cap, dtype=torch.int64, device=device)
    out_conv_acc = torch.empty(cap, dtype=torch.int64, device=device)
    out_conv_i32 = torch.empty(cap, dtype=torch.int32, device=device)
    out_ckpt_write = torch.empty((cap, width), dtype=torch.int32, device=device)
    torch.ops.xllm_ops.gdn_update_verify_metadata(
        src_read,
        src_write,
        src_acc,
        width,
        out_read,
        out_write,
        out_init,
        out_ckpt_read,
        out_conv_i64,
        out_conv_acc,
        out_conv_i32,
        out_ckpt_write,
    )
    assert out_ckpt_write.tolist() == [
        [12, 13, 14, 15],
        [4, 5, 6, 7],
        [-1, -1, -1, -1],
        [-1, -1, -1, -1],
        [-1, -1, -1, -1],
    ]

    # 2) Verify musa_gdn_mtp_ckpt_available + numerical accuracy across batch buckets.
    hq, hv, d = 8, 24, 128
    assert torch.ops.xllm_ops.musa_gdn_mtp_ckpt_available(hq, hv, width)
    scale = d**-0.5
    qkv_dim = (2 * hq + hv) * d
    torch.manual_seed(2026)
    a_log = torch.randn(hv, dtype=torch.float32, device=device) * 0.2 - 1.0
    dt_bias = torch.randn(hv, dtype=torch.float32, device=device) * 0.1
    offsets = torch.arange(width, dtype=torch.int32, device=device).unsqueeze(0)

    for requests in (1, 2, 3, 4, 8, 15, 16):
        pool_slots = (requests + 3) * width
        mixed_qkv = torch.randn(requests, width, qkv_dim, dtype=torch.bfloat16, device=device) * 0.1
        a = torch.randn(requests, width, hv, dtype=torch.bfloat16, device=device) * 0.1
        b = torch.randn(requests, width, hv, dtype=torch.bfloat16, device=device) * 0.1
        base_state = torch.randn(pool_slots, hv, d, d, dtype=torch.float32, device=device) * 0.05
        base_state[0].zero_()

        read_slots = torch.arange(1, requests + 1, dtype=torch.int32, device=device)
        if requests >= 4:
            read_slots[0] = 0  # exercise initial-zero read slot
        write_slots = torch.arange(1, requests + 1, dtype=torch.int32, device=device)
        if requests >= 4:
            write_slots[-1] = -1  # exercise inactive/padded request
        active = write_slots > 0
        read_offsets = torch.arange(requests, dtype=torch.int32, device=device) % width
        if requests >= 2:
            read_offsets[0 if requests < 4 else 1] = 0
            read_offsets[requests - 1 if requests < 4 else requests - 2] = width - 1
        ckpt_read = torch.where(active, torch.where(read_slots > 0, read_slots * width + read_offsets, 0), -1)
        ckpt_write = torch.where(active.unsqueeze(1), write_slots.unsqueeze(1) * width + offsets, -1)

        ref_state = base_state.clone()
        ref_out, ref_inter = gated_delta_rule_spec_verify(mixed_qkv, a, b, a_log, dt_bias, ref_state, ckpt_read, scale)
        publish_gdn_verify_checkpoints(ref_inter, ref_state, write_slots)

        got_state = base_state.clone()
        got_out = torch.ops.xllm_ops.musa_gdn_mtp_verify_ckpt(
            mixed_qkv, a, b, a_log, dt_bias, got_state, ckpt_read, ckpt_write, scale
        )
        torch.testing.assert_close(got_out.reshape(-1, hv, d), ref_out, rtol=1e-2, atol=1e-2)
        active_ckpts = ckpt_write[ckpt_write >= 0].to(torch.long)
        torch.testing.assert_close(
            got_state.index_select(0, active_ckpts),
            ref_state.index_select(0, active_ckpts),
            rtol=1e-3,
            atol=1e-3,
        )
        # Ensure inactive slots are untouched
        inactive_mask = torch.ones(pool_slots, dtype=torch.bool, device=device)
        inactive_mask[active_ckpts] = False
        torch.testing.assert_close(got_state[inactive_mask], base_state[inactive_mask], rtol=0, atol=0)

    # Also verify width=2 (hq=8, hv=24) and (hq=4, hv=12, width=3) at requests=2.
    for g_hq, g_hv, g_w in ((8, 24, 2), (4, 12, 3)):
        assert torch.ops.xllm_ops.musa_gdn_mtp_ckpt_available(g_hq, g_hv, g_w)
        g_req = 2
        g_pool = (g_req + 2) * g_w
        g_qkv_dim = (2 * g_hq + g_hv) * d
        g_qkv = torch.randn(g_req, g_w, g_qkv_dim, dtype=torch.bfloat16, device=device) * 0.1
        g_a = torch.randn(g_req, g_w, g_hv, dtype=torch.bfloat16, device=device) * 0.1
        g_b = torch.randn(g_req, g_w, g_hv, dtype=torch.bfloat16, device=device) * 0.1
        g_alog = torch.randn(g_hv, dtype=torch.float32, device=device) * 0.2 - 1.0
        g_dt = torch.randn(g_hv, dtype=torch.float32, device=device) * 0.1
        g_base = torch.randn(g_pool, g_hv, d, d, dtype=torch.float32, device=device) * 0.05
        g_slots = torch.arange(1, g_req + 1, dtype=torch.int32, device=device)
        g_read = torch.tensor([1 * g_w + 0, 2 * g_w + (g_w - 1)], dtype=torch.int32, device=device)
        g_write = g_slots.unsqueeze(1) * g_w + torch.arange(g_w, dtype=torch.int32, device=device).unsqueeze(0)
        g_ref_state = g_base.clone()
        g_ref_out, g_ref_inter = gated_delta_rule_spec_verify(g_qkv, g_a, g_b, g_alog, g_dt, g_ref_state, g_read, scale)
        publish_gdn_verify_checkpoints(g_ref_inter, g_ref_state, g_slots)
        g_got_state = g_base.clone()
        g_got_out = torch.ops.xllm_ops.musa_gdn_mtp_verify_ckpt(
            g_qkv, g_a, g_b, g_alog, g_dt, g_got_state, g_read, g_write, scale
        )
        torch.testing.assert_close(g_got_out.reshape(-1, g_hv, d), g_ref_out, rtol=1e-2, atol=1e-2)
        g_active = g_write.reshape(-1).to(torch.long)
        torch.testing.assert_close(
            g_got_state.index_select(0, g_active),
            g_ref_state.index_select(0, g_active),
            rtol=1e-3,
            atol=1e-3,
        )


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_gdn_verify_swap_hazard_bounds_and_aot_recipes() -> None:
    import sys
    from dataclasses import replace
    from types import SimpleNamespace

    from mate.gdn_kernels.tilelang import gdn_mtp

    from xllm.python_v2.model_executor.input_batch import InputBatch
    from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
    from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import (
        GdnMetadataBuilder,
        InplaceVerifyGdnMetadataBuilder,
        Qwen4GdnMetadataBuilder,
    )
    from xllm.python_v2.platforms.musa.ops.attention.gdn import Qwen3_5GatedDeltaNet
    from xllm.python_v2.platforms.musa.ops.cache import LayerCache
    from xllm.python_v2.platforms.musa.ops.normalization import rms_norm_gated
    from xllm.python_v2.platforms.musa.ops.tilelang.gated_delta_net import gated_delta_rule_spec_verify
    from xllm.python_v2.platforms.musa.ops.tilelang.gdn_state import publish_gdn_verify_checkpoints

    # [P3] Verify exactly 18 distinct AOT recipes exist.
    kernels_dir = str(Path(__file__).resolve().parents[2] / "xllm" / "core" / "kernels" / "musa")
    if kernels_dir not in sys.path:
        sys.path.insert(0, kernels_dir)
    import aot_config

    mtp_recipes = [r for r in aot_config.OPERATOR_RECIPES if r["kind"] == "gdn_mtp_ckpt"]
    assert len(mtp_recipes) == 18
    seen_cfgs = set()
    for r in mtp_recipes:
        c = r["config"]
        cfg = gdn_mtp._get_mtp_config(
            batch_size=c["rep_batch"],
            seq_len=c["seq_len"],
            num_v_heads=c["H"],
            v_dim=128,
            cache_intermediate_states=True,
            state_dtype="float32",
        )
        sig = (c["Hg"], c["H"], c["seq_len"], *cfg)
        assert sig not in seen_cfgs
        seen_cfgs.add(sig)

    device = torch.device("musa", 0)
    width = 4

    # [P2] Verify accepted clamp [1, width] in gdn_update_verify_metadata.
    src_read = torch.tensor([1, 2, 1], dtype=torch.int32, device=device)
    src_write = torch.tensor([1, 2, 3], dtype=torch.int32, device=device)
    src_acc = torch.tensor([0, width + 3, 2], dtype=torch.int32, device=device)
    out_read = torch.empty(3, dtype=torch.int32, device=device)
    out_write = torch.empty(3, dtype=torch.int32, device=device)
    out_init = torch.empty(3, dtype=torch.bool, device=device)
    out_ckpt_read = torch.empty(3, dtype=torch.int32, device=device)
    out_conv_i64 = torch.empty(3, dtype=torch.int64, device=device)
    out_conv_acc = torch.empty(3, dtype=torch.int64, device=device)
    out_conv_i32 = torch.empty(3, dtype=torch.int32, device=device)
    out_ckpt_write = torch.empty((3, width), dtype=torch.int32, device=device)
    torch.ops.xllm_ops.gdn_update_verify_metadata(
        src_read,
        src_write,
        src_acc,
        width,
        out_read,
        out_write,
        out_init,
        out_ckpt_read,
        out_conv_i64,
        out_conv_acc,
        out_conv_i32,
        out_ckpt_write,
    )
    assert out_conv_acc.tolist() == [1, width, 2]
    assert out_ckpt_read.tolist() == [4, 2 * width + width - 1, 1 * width + 1]

    # [P2] Verify device-side pool_size & reserved slot-0 protection in musa_gdn_mtp_verify_ckpt.
    hq, hv, d = 8, 24, 128
    pool_slots = 4 * width  # 16
    scale = d**-0.5
    qkv_dim = (2 * hq + hv) * d
    mixed_qkv = torch.randn(2, width, qkv_dim, dtype=torch.bfloat16, device=device) * 0.1
    a = torch.randn(2, width, hv, dtype=torch.bfloat16, device=device) * 0.1
    b = torch.randn(2, width, hv, dtype=torch.bfloat16, device=device) * 0.1
    a_log = torch.zeros(hv, dtype=torch.float32, device=device)
    dt_bias = torch.zeros(hv, dtype=torch.float32, device=device)
    state = torch.randn(pool_slots, hv, d, d, dtype=torch.float32, device=device)
    state_before = state.clone()
    bad_read = torch.tensor([pool_slots + 5, 4], dtype=torch.int32, device=device)
    bad_write = torch.tensor(
        [[0, 1, 2, 3], [0, width - 1, pool_slots, pool_slots + 7]],
        dtype=torch.int32,
        device=device,
    )
    bad_out = torch.ops.xllm_ops.musa_gdn_mtp_verify_ckpt(
        mixed_qkv, a, b, a_log, dt_bias, state, bad_read, bad_write, scale
    )
    assert bad_out[0].count_nonzero() == 0
    # Reserved slot 0 [0:width] and the entire pool (since all write slots are out-of-range or reserved) stay intact.
    torch.testing.assert_close(state, state_before, rtol=0, atol=0)

    # [P1] Swap hazard: read=[1,2,0,0], write=[2,1,0,0], accepted=[1,4,1,1].
    shared_slot = torch.tensor([1, 2, 0, 0], dtype=torch.int32, device=device)

    def _view(r_ids, w_ids, r_host=None, w_host=None):
        return AttentionMetadataView(
            slot_mapping=torch.zeros(4 * width, dtype=torch.int32, device=device),
            block_table=None,
            kv_seq_lens=None,
            linear_state_read_indices=r_ids,
            linear_state_write_indices=w_ids,
            num_accepted_tokens=torch.tensor([1, width, 1, 1], dtype=torch.int32, device=device),
            is_spec_verify=True,
            linear_state_read_ids_host_values=r_host,
            linear_state_write_ids_host_values=w_host,
        )

    swap_r = torch.tensor([1, 2, 0, 0], dtype=torch.int32, device=device)
    swap_w = torch.tensor([2, 1, 0, 0], dtype=torch.int32, device=device)
    assert not InplaceVerifyGdnMetadataBuilder.can_capture(_view(swap_r, swap_w))
    assert not InplaceVerifyGdnMetadataBuilder.can_capture(_view(swap_r, swap_w, (1, 2, 0, 0), (2, 1, 0, 0)))
    assert not InplaceVerifyGdnMetadataBuilder.can_capture(_view(swap_r, swap_w, (1, 2, 0, 0), (3, 3, 0, 0)))
    assert InplaceVerifyGdnMetadataBuilder.can_capture(_view(swap_r, swap_w, (10, 10, 0, 0), (1, 2, 0, 0)))
    assert InplaceVerifyGdnMetadataBuilder.can_capture(_view(shared_slot, shared_slot))

    cfg = SimpleNamespace(
        hidden_size=5120,
        tp_size=1,
        tp_rank=0,
        linear_num_key_heads=hq,
        linear_num_value_heads=hv,
        linear_key_head_dim=d,
        linear_value_head_dim=d,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        weight_quant_method="",
        linear_output_gate="silu",
    )
    layer = Qwen3_5GatedDeltaNet(cfg, 0, torch.bfloat16, device)
    with torch.no_grad():
        layer.conv1d_weight.normal_(std=0.1)
        layer.dt_bias.zero_()
        layer.A_log.zero_()
        layer.norm_weight.fill_(1.0)
        layer.out_proj.weight.normal_(std=0.01)

    builder = GdnMetadataBuilder((0,), layer.conv_dim, hv, d, d, query_width=width)
    swap_slots = 5 * width
    conv_pool = torch.randn(5, 3 + width - 1, layer.conv_dim, dtype=torch.bfloat16, device=device)
    ssm_pool = torch.randn(swap_slots, hv, d, d, dtype=torch.float32, device=device)
    ssm_pool[:width].zero_()
    builder.bind_kv_caches([LayerCache(conv=conv_pool, ssm=ssm_pool)])
    batch = InputBatch(
        input_ids=torch.zeros(4 * width, dtype=torch.int64, device=device),
        positions=torch.arange(4 * width, dtype=torch.int64, device=device),
        num_reqs=4,
        num_tokens=4 * width,
        num_scheduled_tokens=(width,) * 4,
        num_computed_tokens=(0,) * 4,
        query_start_loc=tuple(range(0, 4 * width + 1, width)),
        is_prefilling=(False,) * 4,
        num_tokens_after_padding=4 * width,
    )
    swap_meta = AttentionMetadataView(
        slot_mapping=torch.zeros(4 * width, dtype=torch.int32, device=device),
        block_table=None,
        kv_seq_lens=None,
        linear_state_read_indices=torch.tensor([1, 2, 0, 0], dtype=torch.int32, device=device),
        linear_state_write_indices=torch.tensor([2, 1, 0, 0], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.tensor([1, width, 1, 1], dtype=torch.int32, device=device),
        is_spec_verify=True,
    )
    qkv = torch.randn(4, width, layer.conv_dim, dtype=torch.bfloat16, device=device) * 0.1
    ga = torch.zeros(4, width, hv, dtype=torch.bfloat16, device=device)
    gb = torch.zeros_like(ga)
    z = torch.randn(4 * width, hv, d, dtype=torch.bfloat16, device=device)

    # Explicit two-phase reference (copy conv, conv1d, two-phase GDN verify, publish checkpoints).
    from xllm.python_v2.platforms.musa.ops.attention.causal_conv1d import causal_conv1d_spec_verify
    from xllm.python_v2.platforms.musa.ops.tilelang.gdn_state import copy_gdn_state_rows

    ref_meta = builder.build(batch, swap_meta)
    ref_conv = conv_pool.clone()
    ref_ssm = ssm_pool.clone()
    with torch.no_grad():
        copy_gdn_state_rows(
            ref_conv, ref_meta.read_state_indices, ref_meta.write_state_indices, ref_meta.has_initial_state
        )
        ref_qkv = causal_conv1d_spec_verify(
            qkv, layer.conv1d_weight, ref_conv, ref_meta.conv_state_indices, ref_meta.conv_num_accepted_tokens
        )
        ref_gdn, ref_inter = gated_delta_rule_spec_verify(
            ref_qkv, ga, gb, layer.A_log, layer.dt_bias, ref_ssm, ref_meta.checkpoint_read_indices, scale
        )
        publish_gdn_verify_checkpoints(ref_inter, ref_ssm, ref_meta.write_state_indices)
        ref_norm = rms_norm_gated(ref_gdn, z, layer.norm_weight, cfg.rms_norm_eps)
        ref_out = layer.out_proj(ref_norm.reshape(-1, layer.value_dim))

    # Run layer._spec_verify in eager mode on the swap scenario.
    eager_conv = conv_pool.clone()
    eager_ssm = ssm_pool.clone()
    eager_cache = replace(ref_meta.state_caches[0], conv_state=eager_conv, ssm_state=eager_ssm)
    with torch.no_grad():
        eager_out = layer._spec_verify(qkv, ga, gb, z, ref_meta, eager_cache, None)
    torch.testing.assert_close(eager_out, ref_out, rtol=0, atol=0)
    torch.testing.assert_close(eager_ssm, ref_ssm, rtol=0, atol=0)
    torch.testing.assert_close(eager_ssm[:width], ssm_pool[:width], rtol=0, atol=0)

    # Also test MUSA Graph replay via GdnMetadataBuilder on the swap scenario.
    graph_conv = conv_pool.clone()
    graph_ssm = ssm_pool.clone()
    builder.bind_kv_caches([LayerCache(conv=graph_conv, ssm=graph_ssm)])
    persistent = builder.allocate_persistent(batch, swap_meta)
    builder.update_persistent(persistent, batch, swap_meta)
    graph_cache = persistent.state_caches[0]
    with torch.no_grad():
        layer._spec_verify(qkv, ga, gb, z, persistent, graph_cache, None)
        graph_conv.copy_(conv_pool)
        graph_ssm.copy_(ssm_pool)
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            graph_out = layer._spec_verify(qkv, ga, gb, z, persistent, graph_cache, None)
        graph_conv.copy_(conv_pool)
        graph_ssm.copy_(ssm_pool)
        graph.replay()
    torch.testing.assert_close(graph_out, ref_out, rtol=0, atol=0)
    torch.testing.assert_close(graph_ssm, ref_ssm, rtol=0, atol=0)
    torch.testing.assert_close(graph_ssm[:width], ssm_pool[:width], rtol=0, atol=0)

    # Defense in depth: InplaceVerifyGdnMetadataBuilder rejects conflicting swap slots on replay.
    inplace_builder = InplaceVerifyGdnMetadataBuilder((0,), layer.conv_dim, hv, d, d, query_width=width)
    inplace_builder.bind_kv_caches([LayerCache(conv=graph_conv, ssm=graph_ssm)])
    qwen4 = Qwen4GdnMetadataBuilder((0,), layer.conv_dim, hv, d, d, query_width=width)
    qwen4.bind_kv_caches([LayerCache(conv=graph_conv, ssm=graph_ssm)])
    valid = _view(shared_slot, shared_slot, (1, 2, 0, 0), (1, 2, 0, 0))
    duplicates = shared_slot.new_tensor([1, 1, 0, 0])
    conflict = _view(duplicates, duplicates, (1, 1, 0, 0), (1, 1, 0, 0))
    assert qwen4.can_capture(valid) and not qwen4.can_capture(conflict)
    assert not qwen4.can_capture(_view(duplicates, duplicates))
    persistent = qwen4.allocate_persistent(batch, valid)
    qwen4.update_persistent(persistent, batch, valid)
    with pytest.raises(ValueError, match="conflict-free"):
        qwen4.update_persistent(persistent, batch, conflict)
    with pytest.raises(ValueError, match="conflict-free"):
        qwen4.build(batch, conflict)
    with pytest.raises(ValueError, match="conflict-free"):
        qwen4.build(batch, _view(swap_r, duplicates))
    assert not qwen4.build(batch, swap_meta).allow_inplace_verify
    disjoint_meta = replace(
        swap_meta,
        linear_state_read_indices=torch.tensor([3, 4, 0, 0], dtype=torch.int32, device=device),
        linear_state_write_indices=torch.tensor([1, 2, 0, 0], dtype=torch.int32, device=device),
        linear_state_read_ids_host_values=(3, 4, 0, 0),
        linear_state_write_ids_host_values=(1, 2, 0, 0),
    )
    inplace_persistent = inplace_builder.allocate_persistent(batch, disjoint_meta)
    assert inplace_persistent.allow_inplace_verify
    inplace_builder.update_persistent(inplace_persistent, batch, disjoint_meta)
    with pytest.raises(ValueError, match="conflict-free"):
        inplace_builder.update_persistent(
            inplace_persistent,
            batch,
            replace(
                swap_meta,
                linear_state_read_ids_host_values=(1, 2, 0, 0),
                linear_state_write_ids_host_values=(2, 1, 0, 0),
            ),
        )


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_target_lm_head_exact_bf16_on_rescore_counterexample() -> None:
    from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM
    from xllm.python_v2.platforms.musa.ops.fp8_lm_head import quantize_weight_block_fp8
    from xllm.python_v2.platforms.musa.ops.linear import ColumnParallelLinear, prepare_column_parallel_weight

    device = torch.device("musa")
    hidden = torch.zeros(1, 5120, dtype=torch.bfloat16, device=device)
    hidden[0, 0] = 1.0
    weight = torch.zeros(256, 5120, dtype=torch.bfloat16, device=device)
    weight[0, 0] = 1.0234375
    weight[1:8, 0] = 1.015625
    weight[128, 0] = 1.0
    weight[10, 1] = 1.046875
    weight[129, 1] = 1.03125

    # Sanity check: the reviewer's counterexample triggers an inversion under raw FP8.
    w_fp8, w_scale = quantize_weight_block_fp8(weight)
    raw_fp8 = w_fp8[:, 0].float() * w_scale[:, 0].repeat_interleave(128)
    assert raw_fp8[0].item() == raw_fp8[7].item()
    assert raw_fp8[128].item() > weight[0, 0].float().item()

    # Exact BF16 target LM head selects token 0, never token 128.
    model = Qwen3_5ForCausalLM.__new__(Qwen3_5ForCausalLM)
    torch.nn.Module.__init__(model)
    model.cfg = Qwen3_5Config.from_dict(
        {
            "hidden_size": 5120,
            "intermediate_size": 5120,
            "num_hidden_layers": 1,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 256,
            "layer_types": ["full_attention"],
            "weight_quant_method": "fp8",
        }
    )
    model.lm_head = ColumnParallelLinear(5120, 256, 1, gather_output=True, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        model.lm_head.weight.copy_(weight)
        model.lm_head.weight.data = prepare_column_parallel_weight(model.lm_head.weight.data)

    logits = model.compute_logits(hidden, None)
    assert logits.argmax(dim=-1).item() == 0
    assert model.tp_greedy_tokens(hidden).item() == 0


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_row_argmax_and_greedy_spec_accept() -> None:
    torch.manual_seed(7)
    device = torch.device("musa")
    row_argmax = torch.ops.xllm_ops.row_argmax
    row_argmax_with_values = torch.ops.xllm_ops.row_argmax_with_values
    greedy_spec_accept = torch.ops.xllm_ops.greedy_spec_accept

    for cols in (16384, 124160):
        logits = torch.randn(8, cols, dtype=torch.bfloat16, device=device)
        # Tie-breaking: lower index must win.
        logits[1].fill_(0.0)
        logits[1, 100] = 5.0
        logits[1, 5000] = 5.0
        # NaN ranks above finite values; lower NaN index wins.
        logits[2, 200] = float("nan")
        logits[2, 9000] = float("nan")
        logits[3].fill_(float("-inf"))
        logits[3, cols - 1] = 1.0

        expected_idx = logits.argmax(dim=-1)
        got_idx = row_argmax(logits)
        torch.testing.assert_close(got_idx, expected_idx)

        assert got_idx[1].item() == 100
        assert got_idx[2].item() == 200
        assert got_idx[3].item() == cols - 1

        got_vals, got_idx2 = row_argmax_with_values(logits)
        torch.testing.assert_close(got_idx2, got_idx)
        finite_rows = torch.tensor([0, 1, 3, 4, 5, 6, 7], device=device)
        torch.testing.assert_close(
            got_vals.index_select(0, finite_rows),
            logits.index_select(0, finite_rows).max(dim=-1).values.float(),
            rtol=0,
            atol=0,
        )
        assert torch.isnan(got_vals[2]).item()

        col_ids = torch.arange(cols, dtype=torch.int64, device=device) * 2 + 1
        mapped_idx = row_argmax(logits, col_ids)
        torch.testing.assert_close(mapped_idx, col_ids.index_select(0, got_idx))

    target_ids = torch.tensor(
        [[10, 20, 30, 40], [1, 2, 3, 4], [7, 8, 9, 10], [5, 6, 7, 8]],
        dtype=torch.int64,
        device=device,
    )
    for draft_dtype in (torch.int32, torch.int64):
        draft_ids = torch.tensor(
            [[10, 20, 30], [1, 99, 3], [0, 8, 9], [5, 6, 0]],
            dtype=draft_dtype,
            device=device,
        )
        expected = torch.tensor(
            [[10, 20, 30, 40], [1, 2, -1, -1], [7, -1, -1, -1], [5, 6, 7, -1]],
            dtype=torch.int64,
            device=device,
        )
        got = greedy_spec_accept(target_ids.reshape(-1), draft_ids)
        torch.testing.assert_close(got, expected)

    from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed

    big_logits = torch.empty((65536, 16384), dtype=torch.bfloat16, device=device)
    assert not distributed._can_use_row_argmax(big_logits)
    del big_logits
    _assert_check_aborts(
        "x = torch.empty((65536, 16384), dtype=torch.bfloat16, device='musa:0')\ntorch.ops.xllm_ops.row_argmax(x)\n"
    )


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_tp2_ipc_ops_validation() -> None:
    """Verify TP2 IPC ops validate output dtype, pointer tables, and non-null alignment."""
    setup = (
        "dev = torch.device('musa', 0)\n"
        "good_ptrs = torch.full((8,), 128, dtype=torch.int64, device='cpu')\n"
        "inp = torch.zeros((2, 16), dtype=torch.bfloat16, device=dev)\n"
        "out = torch.zeros((2, 32), dtype=torch.bfloat16, device=dev)\n"
        "out_u8 = torch.zeros((2, 32), dtype=torch.uint8, device=dev)\n"
        "lv = torch.zeros((2,), dtype=torch.float32, device=dev)\n"
        "li = torch.zeros((2,), dtype=torch.int64, device=dev)\n"
        "gi = torch.zeros((2,), dtype=torch.int64, device=dev)\n"
    )
    # tp_ipc_all_gather_last_dim: mismatched output dtype
    _assert_check_aborts(
        setup + "torch.ops.xllm_ops.tp_ipc_all_gather_last_dim(good_ptrs, good_ptrs, inp, out_u8, 0, 2, 1024)\n"
    )
    # tp_ipc_all_gather_last_dim: invalid pointer tables & null/unaligned peer pointers
    for expr in (
        "good_ptrs.to(dev), good_ptrs",
        "torch.full((8,), 128, dtype=torch.int32), good_ptrs",
        "torch.full((2,), 128, dtype=torch.int64), good_ptrs",
        "torch.full((16,), 128, dtype=torch.int64)[::2], good_ptrs",
        "torch.zeros((8,), dtype=torch.int64), good_ptrs",
        "good_ptrs, torch.full((8,), 16, dtype=torch.int64)",
        "torch.full((8,), 8, dtype=torch.int64), good_ptrs",
    ):
        _assert_check_aborts(setup + f"torch.ops.xllm_ops.tp_ipc_all_gather_last_dim({expr}, inp, out, 0, 2, 1024)\n")
    # tp_ipc_argmax_reduce: invalid pointer tables & null/unaligned peer pointers
    for expr in (
        "good_ptrs.to(dev), good_ptrs",
        "torch.full((8,), 128, dtype=torch.int32), good_ptrs",
        "torch.full((2,), 128, dtype=torch.int64), good_ptrs",
        "torch.full((16,), 128, dtype=torch.int64)[::2], good_ptrs",
        "torch.zeros((8,), dtype=torch.int64), good_ptrs",
        "good_ptrs, torch.full((8,), 16, dtype=torch.int64)",
        "torch.full((8,), 8, dtype=torch.int64), good_ptrs",
    ):
        _assert_check_aborts(setup + f"torch.ops.xllm_ops.tp_ipc_argmax_reduce({expr}, lv, li, gi, 16, 0, 2)\n")


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_fp8_draft_lm_head() -> None:
    from xllm.python_v2.platforms.musa.ops.fp8_lm_head import MusaFP8DraftLMHead
    from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import quantize_fp8

    torch.manual_seed(123)
    device = torch.device("musa")
    hidden_dim = 5120
    local_vocab = 2048
    weight = torch.randn(local_vocab, hidden_dim, dtype=torch.bfloat16, device=device) * 0.02
    draft_head = MusaFP8DraftLMHead.from_bf16_weight(weight, tp_size=1)

    empty_h = torch.empty((0, hidden_dim), dtype=torch.bfloat16, device=device)
    assert draft_head.greedy_tokens(empty_h).shape == (0,)

    hidden = torch.randn(32, hidden_dim, dtype=torch.bfloat16, device=device)
    draft_tokens = draft_head.greedy_tokens(hidden)
    assert draft_tokens.shape == (32,)
    assert draft_tokens.dtype == torch.int64
    quantized, scales = quantize_fp8(hidden)
    inputs = quantized.float().unflatten(1, (-1, 128)) * scales.unsqueeze(-1)
    blocks = draft_head.weight_fp8.float().view(local_vocab // 128, 128, hidden_dim // 128, 128)
    dequantized = blocks * draft_head.weight_scale[:, None, :, None]
    logits = inputs.flatten(1).cpu() @ dequantized.reshape_as(weight).cpu().t()
    torch.testing.assert_close(draft_tokens.cpu(), logits.bfloat16().argmax(dim=-1))

    batches = 64
    matches = [draft_tokens == torch.nn.functional.linear(hidden, weight).argmax(dim=-1)]
    for _ in range(batches - 1):
        sample = torch.randn_like(hidden)
        expected = torch.nn.functional.linear(sample, weight).argmax(dim=-1)
        matches.append(draft_head.greedy_tokens(sample) == expected)
    draft_match = torch.stack(matches).float().mean().item()
    assert draft_match >= 0.9, f"FP8 draft LM head greedy match rate too low: {draft_match}"

    global_ids = torch.arange(local_vocab, dtype=torch.int64, device=device) * 3 + 5
    mapped_head = MusaFP8DraftLMHead.from_bf16_weight(weight, tp_size=1, global_ids=global_ids)
    torch.testing.assert_close(mapped_head.greedy_tokens(hidden), global_ids.index_select(0, draft_tokens))

    # Option A: BF16 Qwen3.5 MTP models also auto-enable full-vocab FP8 draft LM head on MUSA.
    from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5Config
    from xllm.python_v2.platforms.musa.models.speculative.qwen3_5_mtp import Qwen3_5MtpForCausalLM

    draft_bf16 = Qwen3_5MtpForCausalLM.__new__(Qwen3_5MtpForCausalLM)
    torch.nn.Module.__init__(draft_bf16)
    draft_bf16.device = device
    draft_bf16.cfg = Qwen3_5Config.from_dict(
        {
            "hidden_size": hidden_dim,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": local_vocab,
            "tp_size": 1,
            "layer_types": ["full_attention"],
            "weight_quant_method": "",
        }
    )
    auto_head = draft_bf16._maybe_build_fp8_draft_lm_head(weight)
    if _has_mp31_musa():
        assert isinstance(auto_head, MusaFP8DraftLMHead)
        assert auto_head.global_ids is None
    else:
        assert auto_head is None


def test_qwen3_5_mtp_share_lm_head_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5Config
    from xllm.python_v2.platforms.musa.models.speculative.qwen3_5_mtp import Qwen3_5MtpForCausalLM
    from xllm.python_v2.platforms.musa.ops.linear import ColumnParallelLinear, prepare_column_parallel_weight

    vocab, hidden, tp_size = 256, 128, 2
    local_vocab = vocab // tp_size

    def _make_weight(peak_token: int) -> torch.Tensor:
        w = torch.zeros(vocab, hidden, dtype=torch.bfloat16)
        w[peak_token, 0] = 5.0
        return w

    def _make_state(source_kind: str, weight: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        state = {
            "mtp.fc.weight": torch.zeros(hidden, 2 * hidden, dtype=torch.bfloat16),
            "embed_tokens.weight": _make_weight(3),
        }
        if source_kind == "mtp.lm_head.weight":
            state["mtp.lm_head.weight"] = weight
        elif source_kind == "lm_head.weight":
            state["lm_head.weight"] = weight
        elif source_kind == "embed_tokens.weight":
            state["embed_tokens.weight"] = weight
        else:
            raise AssertionError(source_kind)
        return [state]

    def _make_draft(*, tie_word_embeddings: bool = True, lm_head_present: bool = True) -> Qwen3_5MtpForCausalLM:
        draft = Qwen3_5MtpForCausalLM.__new__(Qwen3_5MtpForCausalLM)
        torch.nn.Module.__init__(draft)
        draft.device = torch.device("cpu")
        draft.dtype = torch.bfloat16
        draft.cfg = Qwen3_5Config.from_dict(
            {
                "hidden_size": hidden,
                "intermediate_size": 256,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "vocab_size": vocab,
                "tp_size": tp_size,
                "tp_rank": 0,
                "tie_word_embeddings": tie_word_embeddings,
                "layer_types": ["full_attention"],
                "weight_quant_method": "fp8",
            }
        )
        draft.model = SimpleNamespace(load_weights=lambda _: None)
        draft.lm_head = (
            ColumnParallelLinear(
                hidden, local_vocab, tp_size, gather_output=True, dtype=torch.bfloat16, device=draft.device
            )
            if lm_head_present
            else None
        )
        draft._fp8_draft_lm_head = None
        return draft

    def _make_target(weight_full: torch.Tensor, *, tp_size_override: int = tp_size, cfg_present: bool = True):
        head = ColumnParallelLinear(
            hidden, local_vocab, tp_size_override, gather_output=True, dtype=torch.bfloat16, device=torch.device("cpu")
        )
        head.weight.data = prepare_column_parallel_weight(weight_full.narrow(0, 0, local_vocab).clone())
        cfg = SimpleNamespace(tp_size=tp_size_override, weight_quant_method="fp8") if cfg_present else None
        return SimpleNamespace(get_lm_head=lambda: head, cfg=cfg), head

    draft_weight = _make_weight(7)
    target_weight = _make_weight(11)
    target, target_head = _make_target(target_weight)

    # 1. Real load_weights -> share_lm_head across all 3 independent sources preserves Draft argmax (token 7).
    for source_kind in ("mtp.lm_head.weight", "lm_head.weight", "embed_tokens.weight"):
        draft = _make_draft(tie_word_embeddings=True)
        draft.load_weights(_make_state(source_kind, draft_weight))
        orig_head = draft.lm_head
        draft.share_lm_head(target)
        assert draft.lm_head is orig_head, f"{source_kind} was overwritten by Target"
        assert draft.lm_head.weight[:, 0].argmax().item() == 7
        assert target_head.weight[:, 0].argmax().item() == 11

    # 2. Same-source weight (equal to Target) deduplicates lm_head and reuses existing FP8 head;
    #    reloading an independent Draft afterwards MUST unalias and NOT mutate Target's weight.
    for source_kind in ("lm_head.weight", "embed_tokens.weight"):
        draft = _make_draft(tie_word_embeddings=True)
        built_fp8 = SimpleNamespace(tag=f"fp8_{source_kind}")
        build_calls: list[int] = []

        def _build(_w: torch.Tensor, *, _sentinel=built_fp8, _calls=build_calls):
            _calls.append(1)
            return _sentinel

        monkeypatch.setattr(draft, "_maybe_build_fp8_draft_lm_head", _build)
        draft.load_weights(_make_state(source_kind, target_weight))
        assert len(build_calls) == 1
        draft.share_lm_head(target)
        assert draft.lm_head is target_head
        assert draft._fp8_draft_lm_head is built_fp8
        assert len(build_calls) == 1  # reused without rebuilding

        # Calling share_lm_head again with the same aliased source is idempotent.
        draft.share_lm_head(target)
        assert len(build_calls) == 1

        # Reloading an independent Draft must unalias and keep Target intact.
        draft.load_weights(_make_state("mtp.lm_head.weight", draft_weight))
        assert draft.lm_head is not target_head
        assert draft.lm_head.weight[:, 0].argmax().item() == 7
        assert target_head.weight[:, 0].argmax().item() == 11

    # 3. Missing Draft lm_head (None) accepts valid Target and builds FP8 head.
    draft_none = _make_draft(lm_head_present=False)
    sentinel_fp8 = SimpleNamespace(tag="built_from_target")
    monkeypatch.setattr(draft_none, "_maybe_build_fp8_draft_lm_head", lambda w: sentinel_fp8)
    draft_none.share_lm_head(target)
    assert draft_none.lm_head is target_head
    assert draft_none._fp8_draft_lm_head is sentinel_fp8

    # 4. Boundary rejections: missing cfg, mismatched tp_size, wrong dtype, wrong device, wrong shape.
    draft_guard = _make_draft(lm_head_present=False)
    bad_no_cfg, _ = _make_target(target_weight, cfg_present=False)
    bad_tp, _ = _make_target(target_weight, tp_size_override=4)
    bad_dtype_head = SimpleNamespace(weight=target_head.weight.float(), tp_size=tp_size)
    bad_dtype = SimpleNamespace(get_lm_head=lambda: bad_dtype_head, cfg=SimpleNamespace(tp_size=tp_size))
    bad_shape_head = SimpleNamespace(
        weight=torch.zeros((local_vocab * 2, hidden), dtype=torch.bfloat16), tp_size=tp_size
    )
    bad_shape = SimpleNamespace(get_lm_head=lambda: bad_shape_head, cfg=SimpleNamespace(tp_size=tp_size))
    bad_dev_head = SimpleNamespace(weight=target_head.weight.to("meta"), tp_size=tp_size)
    bad_dev = SimpleNamespace(get_lm_head=lambda: bad_dev_head, cfg=SimpleNamespace(tp_size=tp_size))
    for bad_source in (bad_no_cfg, bad_tp, bad_dtype, bad_shape, bad_dev):
        draft_guard.share_lm_head(bad_source)
        assert draft_guard.lm_head is None

    # 5. Target in-place reload (same lm_head module) invalidates & rebuilds Draft FP8 head,
    #    while repeat share_lm_head at the same version does NOT re-quantize.
    from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5ForCausalLM

    real_target = Qwen3_5ForCausalLM.__new__(Qwen3_5ForCausalLM)
    torch.nn.Module.__init__(real_target)
    real_target.device = torch.device("cpu")
    real_target.dtype = torch.bfloat16
    real_target.cfg = Qwen3_5Config.from_dict(
        {
            "hidden_size": hidden,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": vocab,
            "tp_size": tp_size,
            "tp_rank": 0,
            "tie_word_embeddings": False,
            "layer_types": ["full_attention"],
            "weight_quant_method": "",
        }
    )
    real_target.model = SimpleNamespace(load_weights=lambda _: None)
    real_target.lm_head = ColumnParallelLinear(
        hidden, local_vocab, tp_size, gather_output=True, dtype=torch.bfloat16, device=real_target.device
    )
    real_target_head_obj = real_target.lm_head
    real_target.load_weights([{"lm_head.weight": draft_weight}])

    draft_reload = _make_draft(tie_word_embeddings=False)
    reload_builds: list[int] = []

    def _build_tracking_argmax(w: torch.Tensor):
        reload_builds.append(int(w[:, 0].argmax().item()))
        return SimpleNamespace(col0_argmax=reload_builds[-1])

    monkeypatch.setattr(draft_reload, "_maybe_build_fp8_draft_lm_head", _build_tracking_argmax)
    draft_reload.load_weights(
        [
            {
                "mtp.fc.weight": torch.zeros(hidden, 2 * hidden, dtype=torch.bfloat16),
                "embed_tokens.weight": _make_weight(3),
                "lm_head.weight": draft_weight,
            }
        ]
    )
    draft_reload.share_lm_head(real_target)
    assert reload_builds == [7]
    assert draft_reload.lm_head is real_target_head_obj
    assert real_target.lm_head.weight[:, 0].argmax().item() == 7
    assert draft_reload.lm_head.weight[:, 0].argmax().item() == 7
    assert draft_reload._fp8_draft_lm_head.col0_argmax == 7

    # Same version repeated share_lm_head must NOT re-quantize.
    draft_reload.share_lm_head(real_target)
    assert reload_builds == [7]

    # Target reloads in-place on the SAME lm_head module -> FP8 copy MUST rebuild to argmax 11.
    real_target.load_weights([{"lm_head.weight": target_weight}])
    assert real_target.lm_head is real_target_head_obj
    draft_reload.share_lm_head(real_target)
    assert reload_builds == [7, 11]
    assert real_target.lm_head.weight[:, 0].argmax().item() == 11
    assert draft_reload.lm_head.weight[:, 0].argmax().item() == 11
    assert draft_reload._fp8_draft_lm_head.col0_argmax == 11

    # Repeating share_lm_head at the new version must NOT re-quantize again.
    draft_reload.share_lm_head(real_target)
    assert reload_builds == [7, 11]

    # Raw in-place weight mutation (without load_weights) also triggers rebuild via weight._version.
    mutated = _make_weight(19)
    with torch.no_grad():
        real_target.lm_head.weight.copy_(mutated.narrow(0, 0, local_vocab))
    draft_reload.share_lm_head(real_target)
    assert reload_builds == [7, 11, 19]
    assert draft_reload._fp8_draft_lm_head.col0_argmax == 19

    # 6. Inference tensors do not track _version; share_lm_head must use explicit _weight_version without failing.
    with torch.inference_mode():
        inf_target = Qwen3_5ForCausalLM.__new__(Qwen3_5ForCausalLM)
        torch.nn.Module.__init__(inf_target)
        inf_target.device = torch.device("cpu")
        inf_target.dtype = torch.bfloat16
        inf_target.cfg = real_target.cfg
        inf_target.model = SimpleNamespace(load_weights=lambda _: None)
        inf_target.lm_head = ColumnParallelLinear(
            hidden, local_vocab, tp_size, gather_output=True, dtype=torch.bfloat16, device=inf_target.device
        )
        assert torch.is_inference(inf_target.lm_head.weight)
        inf_target.load_weights([{"lm_head.weight": draft_weight}])
        assert torch.is_inference(inf_target.lm_head.weight)

    draft_inf = _make_draft(tie_word_embeddings=False, lm_head_present=False)
    inf_builds: list[int] = []

    def _build_inf(w: torch.Tensor):
        inf_builds.append(int(w[:, 0].argmax().item()))
        return SimpleNamespace(col0_argmax=inf_builds[-1])

    monkeypatch.setattr(draft_inf, "_maybe_build_fp8_draft_lm_head", _build_inf)
    draft_inf.share_lm_head(inf_target)
    assert inf_builds == [7]
    assert draft_inf.lm_head is inf_target.lm_head
    assert draft_inf._fp8_draft_lm_head.col0_argmax == 7

    # Repeated share at same explicit version must NOT rebuild.
    draft_inf.share_lm_head(inf_target)
    assert inf_builds == [7]

    # Reloading inference target bumps _weight_version and refreshes Draft FP8 head.
    with torch.inference_mode():
        inf_target.load_weights([{"lm_head.weight": target_weight}])
    draft_inf.share_lm_head(inf_target)
    assert inf_builds == [7, 11]
    assert draft_inf._fp8_draft_lm_head.col0_argmax == 11

    draft_inf.share_lm_head(inf_target)
    assert inf_builds == [7, 11]


def test_non_mp31_device_disables_fp8_draft_lm_head_and_skinny_gemm(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import ModuleType, SimpleNamespace

    from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5Config
    from xllm.python_v2.platforms.musa.models.speculative.qwen3_5_mtp import Qwen3_5MtpForCausalLM
    from xllm.python_v2.platforms.musa.ops.fp8_lm_head import MusaFP8DraftLMHead, supports_fp8_draft_lm_head
    from xllm.python_v2.platforms.musa.ops.tilelang import fp8 as fp8_mod

    device = SimpleNamespace(type="musa", index=0)
    cols, k = 124160, 5120
    k_blocks = k // 128

    def _stub_tensor(shape: tuple[int, ...], dtype: torch.dtype, dev: torch.device = device):
        return SimpleNamespace(
            shape=shape,
            ndim=len(shape),
            dtype=dtype,
            device=dev,
            is_contiguous=lambda: True,
            data_ptr=lambda: 64,
        )

    draft = Qwen3_5MtpForCausalLM.__new__(Qwen3_5MtpForCausalLM)
    torch.nn.Module.__init__(draft)
    draft.device = device
    draft.dtype = torch.bfloat16
    draft.cfg = Qwen3_5Config.from_dict(
        {
            "hidden_size": k,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": cols,
            "tp_size": 1,
            "layer_types": ["full_attention"],
            "weight_quant_method": "",
        }
    )

    bf16_weight = _stub_tensor((cols, k), torch.bfloat16)
    fp8_weight = _stub_tensor((cols, k), torch.float8_e4m3fn)
    fp8_w_scale = _stub_tensor((cols // 128, k_blocks), torch.float32)

    built_heads: list[object] = []
    monkeypatch.setattr(
        MusaFP8DraftLMHead,
        "from_bf16_weight",
        staticmethod(lambda w, **kw: built_heads.append((w.shape, kw)) or SimpleNamespace(tag="fp8")),
    )
    if not hasattr(torch.ops.xllm_ops, "fp8_skinny_gemm"):
        monkeypatch.setattr(torch.ops.xllm_ops, "fp8_skinny_gemm", lambda *a: None, raising=False)
    if not hasattr(torch.ops.xllm_ops, "fp8_block_gemm_nt"):
        monkeypatch.setattr(torch.ops.xllm_ops, "fp8_block_gemm_nt", lambda *a: None, raising=False)

    musa_ns = getattr(torch, "musa", None)
    if musa_ns is None:
        musa_ns = SimpleNamespace(get_device_capability=lambda _d=None: (3, 0), current_device=lambda: 0)
        monkeypatch.setattr(torch, "musa", musa_ns, raising=False)

    fp8_mod._is_mp31_device_index.cache_clear()
    try:
        # Simulate non-MP31 (3, 0): FP8 Draft LM head stays disabled and Skinny GEMM rejects batch 1 and 8.
        monkeypatch.setattr(musa_ns, "get_device_capability", lambda _dev=None: (3, 0))
        assert not fp8_mod.is_mp31_device(device)
        assert not supports_fp8_draft_lm_head(bf16_weight)
        assert draft._maybe_build_fp8_draft_lm_head(bf16_weight) is None
        assert built_heads == []
        for rows in (1, 8):
            q = _stub_tensor((rows, k), torch.float8_e4m3fn)
            s = _stub_tensor((rows, k_blocks), torch.float32)
            out = _stub_tensor((rows, cols), torch.bfloat16)
            assert not fp8_mod._can_use_fp8_skinny_gemm(q, s, fp8_weight, fp8_w_scale, out)

        # Simulate MP31 (3, 1): both paths are enabled.
        fp8_mod._is_mp31_device_index.cache_clear()
        monkeypatch.setattr(musa_ns, "get_device_capability", lambda _dev=None: (3, 1))
        assert fp8_mod.is_mp31_device(device)
        assert supports_fp8_draft_lm_head(bf16_weight)
        assert draft._maybe_build_fp8_draft_lm_head(bf16_weight) is not None
        assert len(built_heads) == 1
        for rows in (1, 8):
            q = _stub_tensor((rows, k), torch.float8_e4m3fn)
            s = _stub_tensor((rows, k_blocks), torch.float32)
            out = _stub_tensor((rows, cols), torch.bfloat16)
            assert fp8_mod._can_use_fp8_skinny_gemm(q, s, fp8_weight, fp8_w_scale, out)

        # Driver/init errors from get_device_capability must propagate, not be masked as False.
        fp8_mod._is_mp31_device_index.cache_clear()

        def _boom(_dev=None):
            raise RuntimeError("driver query failed")

        monkeypatch.setattr(musa_ns, "get_device_capability", _boom)
        with pytest.raises(RuntimeError, match="driver query failed"):
            fp8_mod.is_mp31_device(device)

        # Public fp8_linear_quantized keeps fp8_block_gemm_nt routing for wide matrices (N=65536, K=128)
        # unless the caller explicitly opts out (as MusaFP8DraftLMHead does for N >= 65536).
        fp8_mod._is_mp31_device_index.cache_clear()
        monkeypatch.setattr(musa_ns, "get_device_capability", lambda _dev=None: (3, 1))
        calls: list[str] = []
        monkeypatch.setattr(torch.ops.xllm_ops, "fp8_block_gemm_nt", lambda *a: calls.append("block"))
        fake_mate = ModuleType("mate")
        fake_deep_gemm = ModuleType("mate.deep_gemm")
        fake_deep_gemm.fp8_gemm_nt = lambda *a, **kw: calls.append(f"mudnn:{kw.get('backend')}")
        fake_mate.deep_gemm = fake_deep_gemm
        monkeypatch.setitem(sys.modules, "mate", fake_mate)
        monkeypatch.setitem(sys.modules, "mate.deep_gemm", fake_deep_gemm)
        q128 = _stub_tensor((1, 128), torch.float8_e4m3fn)
        s128 = _stub_tensor((1, 1), torch.float32)
        w65536 = _stub_tensor((65536, 128), torch.float8_e4m3fn)
        ws65536 = _stub_tensor((512, 1), torch.float32)
        o65536 = _stub_tensor((1, 65536), torch.bfloat16)
        fp8_mod.fp8_linear_quantized(q128, s128, w65536, ws65536, output=o65536)
        fp8_mod.fp8_linear_quantized(q128, s128, w65536, ws65536, output=o65536, allow_block_gemm_nt=False)
        assert calls == ["block", "mudnn:mudnn"]
    finally:
        fp8_mod._is_mp31_device_index.cache_clear()


@pytest.mark.skipif(not _has_musa(), reason="MUSA device required")
def test_qwen3_5_mtp_share_lm_head_musa_col_major(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5Config
    from xllm.python_v2.platforms.musa.models.speculative.qwen3_5_mtp import Qwen3_5MtpForCausalLM
    from xllm.python_v2.platforms.musa.ops.fp8_lm_head import MusaFP8DraftLMHead
    from xllm.python_v2.platforms.musa.ops.linear import ColumnParallelLinear, prepare_column_parallel_weight

    device = torch.device("musa", 0)
    vocab, hidden, tp_size = 512, 256, 2
    local_vocab = vocab // tp_size
    torch.manual_seed(77)
    target_full = torch.randn(vocab, hidden, dtype=torch.bfloat16, device=device) * 0.02
    target_head = ColumnParallelLinear(
        hidden, local_vocab, tp_size, gather_output=True, dtype=torch.bfloat16, device=device
    )
    target_head.weight.data = prepare_column_parallel_weight(target_full.narrow(0, 0, local_vocab).clone())
    assert not target_head.weight.is_contiguous()
    target = SimpleNamespace(
        get_lm_head=lambda: target_head,
        cfg=SimpleNamespace(tp_size=tp_size, weight_quant_method=""),
    )

    draft = Qwen3_5MtpForCausalLM.__new__(Qwen3_5MtpForCausalLM)
    torch.nn.Module.__init__(draft)
    draft.device = device
    draft.dtype = torch.bfloat16
    draft.cfg = Qwen3_5Config.from_dict(
        {
            "hidden_size": hidden,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": vocab,
            "tp_size": tp_size,
            "tp_rank": 0,
            "tie_word_embeddings": True,
            "layer_types": ["full_attention"],
            "weight_quant_method": "",
        }
    )
    draft.model = SimpleNamespace(load_weights=lambda _: None)
    draft.lm_head = ColumnParallelLinear(
        hidden, local_vocab, tp_size, gather_output=True, dtype=torch.bfloat16, device=device
    )
    draft._fp8_draft_lm_head = None

    # Same-source col-major weight deduplicates and preserves existing FP8 draft head without rebuilding.
    draft.load_weights(
        [
            {
                "mtp.fc.weight": torch.zeros(hidden, 2 * hidden, dtype=torch.bfloat16, device=device),
                "embed_tokens.weight": target_full,
            }
        ]
    )
    mp31 = _has_mp31_musa()
    if mp31:
        assert isinstance(draft._fp8_draft_lm_head, MusaFP8DraftLMHead)
    else:
        assert draft._fp8_draft_lm_head is None
    orig_fp8 = draft._fp8_draft_lm_head
    draft.share_lm_head(target)
    assert draft.lm_head is target_head
    assert draft._fp8_draft_lm_head is orig_fp8

    # Building from non-contiguous col-major source_weight must NOT call full-matrix .contiguous().
    orig_from_bf16 = MusaFP8DraftLMHead.from_bf16_weight
    seen_contiguous: list[bool] = []

    def _spy(bf16_weight: torch.Tensor, **kwargs):
        seen_contiguous.append(bool(bf16_weight.is_contiguous()))
        return orig_from_bf16(bf16_weight, **kwargs)

    monkeypatch.setattr(MusaFP8DraftLMHead, "from_bf16_weight", staticmethod(_spy))
    draft_none = Qwen3_5MtpForCausalLM.__new__(Qwen3_5MtpForCausalLM)
    torch.nn.Module.__init__(draft_none)
    draft_none.device = device
    draft_none.dtype = torch.bfloat16
    draft_none.cfg = draft.cfg
    draft_none.lm_head = None
    draft_none._fp8_draft_lm_head = None
    draft_none.share_lm_head(target)
    if mp31:
        assert seen_contiguous == [False]
        assert isinstance(draft_none._fp8_draft_lm_head, MusaFP8DraftLMHead)
    else:
        assert seen_contiguous == []
        assert draft_none._fp8_draft_lm_head is None


def _tp2_ipc_lm_head_worker(rank: int, port: int) -> None:
    import torch.distributed as dist

    from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
    from xllm.python_v2.platforms.musa.ops.distributed.all_reduce_norm import (
        get_tp_all_reduce_norm,
        prepare_tp_norm_inputs,
    )

    torch.musa.set_device(rank)
    device = torch.device("musa", rank)
    dist.init_process_group("mccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    distributed.register_group("tp", dist.group.WORLD, device=device)
    try:
        comm = get_tp_all_reduce_norm(device, hidden=5120, tp_size=2, max_rows=256)
        assert comm is not None
        assert comm._argmax_bufs is not None and comm._gather_bufs is not None
        stream = torch.musa.Stream(device=device)
        with torch.musa.stream(stream):
            # 1. Eager tp_argmax on large (row_argmax_with_values) and small (torch.max) vocab shards.
            for cols in (124160, 512):
                torch.manual_seed(900 + cols + rank)
                shard = torch.randn(16, cols, dtype=torch.bfloat16, device=device)
                if cols == 124160:
                    shard[2].fill_(0.0)
                    shard[2, 100] = 9.0
                    if rank == 1:
                        shard[3, 50] = float("nan")
                else:
                    shard[4].fill_(float("-inf"))
                got = distributed.tp_argmax(shard, 2)
                peers = [torch.empty_like(shard) for _ in range(2)]
                dist.all_gather(peers, shard)
                full = torch.cat(peers, dim=-1)
                if cols == 124160:
                    assert got[2].item() == 100
                    assert got[3].item() == cols + 50
                    finite_rows = torch.tensor([0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], device=device)
                    torch.testing.assert_close(
                        got.index_select(0, finite_rows), full.index_select(0, finite_rows).argmax(-1)
                    )
                else:
                    assert got[4].item() == 0, f"expected 0 on all -inf row, got {got[4].item()}"
                    finite_rows = torch.tensor([0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], device=device)
                    torch.testing.assert_close(
                        got.index_select(0, finite_rows), full.index_select(0, finite_rows).argmax(-1)
                    )

            # 2. Eager & Graph tp_all_gather via ipc_all_gather_last_dim, including >2 MiB multi-chunk (4 MiB).
            torch.manual_seed(1234 + rank)
            ag_in = torch.randn(8, 16384, dtype=torch.bfloat16, device=device)
            ag_got = distributed.tp_all_gather(ag_in, dim=-1, world_size=2)
            ag_peers = [torch.empty_like(ag_in) for _ in range(2)]
            dist.all_gather(ag_peers, ag_in)
            torch.testing.assert_close(ag_got, torch.cat(ag_peers, dim=-1), rtol=0, atol=0)

            big_ag_in = torch.randn(128, 16384, dtype=torch.bfloat16, device=device)
            assert big_ag_in.nbytes == 4 * 1024 * 1024
            assert big_ag_in.nbytes > comm._gather_max_bytes
            big_ag_got = distributed.tp_all_gather(big_ag_in, dim=-1, world_size=2)
            big_ag_peers = [torch.empty_like(big_ag_in) for _ in range(2)]
            dist.all_gather(big_ag_peers, big_ag_in)
            torch.testing.assert_close(big_ag_got, torch.cat(big_ag_peers, dim=-1), rtol=0, atol=0)

            with prepare_tp_norm_inputs() as registration:
                distributed.tp_all_gather(big_ag_in, dim=-1, world_size=2)
            big_ag_graph = torch.musa.MUSAGraph()
            with registration.capture(), torch.musa.graph(big_ag_graph, stream=stream, capture_error_mode="relaxed"):
                big_ag_graph_out = distributed.tp_all_gather(big_ag_in, dim=-1, world_size=2)
            registration.bind()
            for step in range(16):
                torch.manual_seed(4000 + step * 10 + rank)
                big_ag_in.normal_()
                big_ag_graph.replay()
                dist.all_gather(big_ag_peers, big_ag_in)
                torch.testing.assert_close(big_ag_graph_out, torch.cat(big_ag_peers, dim=-1), rtol=0, atol=0)

            # 3. Asymmetric storage_offset (rank 0 aligned % 16 == 0, rank 1 unaligned % 16 == 2):
            #    both ranks must still take the IPC all-gather path in eager and Graph replay.
            backing = torch.randn(16385, dtype=torch.bfloat16, device=device)
            offset_in = backing[0:16384].view(1, 16384) if rank == 0 else backing[1:16385].view(1, 16384)
            assert offset_in.is_contiguous()
            assert (offset_in.data_ptr() % 16) == (0 if rank == 0 else 2)
            offset_got = distributed.tp_all_gather(offset_in, dim=-1, world_size=2)
            offset_peers = [torch.empty_like(offset_in) for _ in range(2)]
            dist.all_gather(offset_peers, offset_in.contiguous())
            torch.testing.assert_close(offset_got, torch.cat(offset_peers, dim=-1), rtol=0, atol=0)

            with prepare_tp_norm_inputs() as registration:
                distributed.tp_all_gather(offset_in, dim=-1, world_size=2)
            ag_graph = torch.musa.MUSAGraph()
            with registration.capture(), torch.musa.graph(ag_graph, stream=stream, capture_error_mode="relaxed"):
                ag_graph_out = distributed.tp_all_gather(offset_in, dim=-1, world_size=2)
            registration.bind()
            for step in range(16):
                torch.manual_seed(3000 + step * 10 + rank)
                offset_in.normal_()
                ag_graph.replay()
                dist.all_gather(offset_peers, offset_in.contiguous())
                torch.testing.assert_close(ag_graph_out, torch.cat(offset_peers, dim=-1), rtol=0, atol=0)

            # 4. MUSA Graph capture + replay for TP2 IPC argmax.
            shard = torch.zeros(16, 124160, dtype=torch.bfloat16, device=device)
            with prepare_tp_norm_inputs() as registration:
                distributed.tp_argmax(shard, 2)
            graph = torch.musa.MUSAGraph()
            with registration.capture(), torch.musa.graph(graph, stream=stream, capture_error_mode="relaxed"):
                graph_tokens = distributed.tp_argmax(shard, 2)
            registration.bind()
            peers = [torch.empty_like(shard) for _ in range(2)]
            for step in range(16):
                torch.manual_seed(2000 + step * 10 + rank)
                shard.normal_()
                graph.replay()
                dist.all_gather(peers, shard)
                expected = torch.cat(peers, dim=-1).argmax(-1)
                torch.testing.assert_close(graph_tokens, expected)

            # 5. MUSA Graph capture + replay for cols=512 all -inf row (branchless sentinel sanitization).
            small_shard = torch.zeros(4, 512, dtype=torch.bfloat16, device=device)
            with prepare_tp_norm_inputs() as registration:
                distributed.tp_argmax(small_shard, 2)
            small_graph = torch.musa.MUSAGraph()
            with registration.capture(), torch.musa.graph(small_graph, stream=stream, capture_error_mode="relaxed"):
                small_graph_tokens = distributed.tp_argmax(small_shard, 2)
            registration.bind()
            small_shard.fill_(float("-inf"))
            small_graph.replay()
            assert torch.all(small_graph_tokens == 0).item()

            # 6. TP2 MusaFP8DraftLMHead with non-contiguous col-major shard.
            from xllm.python_v2.platforms.musa.ops.fp8_lm_head import MusaFP8DraftLMHead
            from xllm.python_v2.platforms.musa.ops.linear import prepare_column_parallel_weight
            from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import fp8_linear

            torch.manual_seed(555 + rank)
            w_shard = torch.randn(2048, 5120, dtype=torch.bfloat16, device=device) * 0.02
            w_col = prepare_column_parallel_weight(w_shard.clone())
            assert not w_col.is_contiguous()
            draft_head = MusaFP8DraftLMHead.from_bf16_weight(w_col, tp_size=2)
            torch.manual_seed(777)
            hidden = torch.randn(32, 5120, dtype=torch.bfloat16, device=device)
            got_tokens = draft_head.greedy_tokens(hidden)
            local_fp8_logits = fp8_linear(hidden.contiguous(), draft_head.weight_fp8, draft_head.weight_scale)
            fp8_peers = [torch.empty_like(local_fp8_logits) for _ in range(2)]
            dist.all_gather(fp8_peers, local_fp8_logits)
            torch.testing.assert_close(got_tokens, torch.cat(fp8_peers, dim=-1).argmax(-1))
            local_ref = torch.nn.functional.linear(hidden, w_shard)
            ref_peers = [torch.empty_like(local_ref) for _ in range(2)]
            dist.all_gather(ref_peers, local_ref)
            ref_tokens = torch.cat(ref_peers, dim=-1).argmax(-1)
            match_rate = (got_tokens == ref_tokens).float().mean().item()
            assert match_rate >= 0.75, f"TP2 FP8 draft LM head greedy match rate too low: {match_rate}"
        stream.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _run_tp2_worker(worker: Callable[..., None], *args: object, timeout_s: float, label: str) -> None:
    import time

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    ctx = mp.spawn(worker, args=(port, *args), nprocs=2, join=False)
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            for process in ctx.processes:
                if process.is_alive():
                    process.terminate()
            raise AssertionError(f"{label} timed out")
        if ctx.join(timeout=remaining):
            break


@pytest.mark.skipif(not _has_musa() or torch.musa.device_count() < 2, reason="2+ MUSA GPUs required")
def test_tp2_ipc_argmax_and_all_gather_graph_replay() -> None:
    _run_tp2_worker(_tp2_ipc_lm_head_worker, timeout_s=60.0, label="TP2 IPC argmax/all-gather test")


@pytest.mark.skipif(not _has_musa(), reason="MUSA required")
def test_p0_conv_spec_verify_direct_read() -> None:
    torch.manual_seed(42)
    batch, width, dim = 4, 4, 512
    num_slots = 12
    device = torch.device("musa")
    x = torch.randn(batch, width, dim, dtype=torch.bfloat16, device=device)
    w = torch.randn(dim, 4, dtype=torch.bfloat16, device=device) * 0.2
    state0 = torch.randn(num_slots, width + 2, dim, dtype=torch.bfloat16, device=device)
    read = torch.tensor([1, 2, 5, 0], dtype=torch.int32, device=device)
    write = torch.tensor([6, 7, 5, 8], dtype=torch.int32, device=device)
    has_init = torch.tensor([True, False, True, False], dtype=torch.bool, device=device)
    accepted = torch.tensor([1, 2, 4, 1], dtype=torch.int64, device=device)

    from xllm.python_v2.platforms.musa.ops.attention.causal_conv1d import causal_conv1d_spec_verify
    from xllm.python_v2.platforms.musa.ops.tilelang.gdn_state import copy_gdn_state_rows

    # Reference: copy then verify in-place
    state_ref = state0.clone()
    copy_gdn_state_rows(state_ref, read, write, has_init)
    out_ref = causal_conv1d_spec_verify(x, w, state_ref, write.to(torch.int64), accepted)

    # Fused direct read from read -> write
    state_got = state0.clone()
    out_got = causal_conv1d_spec_verify(
        x, w, state_got, write.to(torch.int64), accepted, read_indices=read, has_initial_state=has_init
    )
    torch.testing.assert_close(out_got, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(state_got, state_ref, rtol=0, atol=0)

    # Also test fused conv+proj path (FP8)
    k = 128
    proj_in = torch.randn(batch * width, k, dtype=torch.bfloat16, device=device) * 0.1
    proj_w = torch.randn(48, k, dtype=torch.bfloat16, device=device) * 0.1
    s_ref2 = state0.clone()
    copy_gdn_state_rows(s_ref2, read, write, has_init)
    c_ref2 = torch.empty_like(x)
    ba_ref2 = torch.empty((batch * width, 48), dtype=torch.bfloat16, device=device)
    torch.ops.xllm_ops.causal_conv1d_mtp_verify_with_projection(
        x.transpose(1, 2), w, s_ref2.transpose(1, 2), write, accepted, c_ref2.transpose(1, 2), proj_in, proj_w, ba_ref2
    )
    s_got2 = state0.clone()
    c_got2 = torch.empty_like(x)
    ba_got2 = torch.empty((batch * width, 48), dtype=torch.bfloat16, device=device)
    torch.ops.xllm_ops.causal_conv1d_mtp_verify_with_projection(
        x.transpose(1, 2),
        w,
        s_got2.transpose(1, 2),
        write,
        accepted,
        c_got2.transpose(1, 2),
        proj_in,
        proj_w,
        ba_got2,
        read,
        has_init,
    )
    torch.testing.assert_close(c_got2, c_ref2, rtol=0, atol=0)
    torch.testing.assert_close(s_got2, s_ref2, rtol=0, atol=0)
    torch.testing.assert_close(ba_got2, ba_ref2, rtol=0, atol=0)

    # read_indices=None with has_initial_state must still honor the mask on both entrypoints.
    s_mask_ref = state0.clone()
    out_mask_ref = causal_conv1d_spec_verify(
        x, w, s_mask_ref, write.to(torch.int64), accepted, read_indices=write, has_initial_state=has_init
    )
    s_mask_got = state0.clone()
    out_mask_got = causal_conv1d_spec_verify(
        x, w, s_mask_got, write.to(torch.int64), accepted, read_indices=None, has_initial_state=has_init
    )
    torch.testing.assert_close(out_mask_got, out_mask_ref, rtol=0, atol=0)
    torch.testing.assert_close(s_mask_got, s_mask_ref, rtol=0, atol=0)

    s_p_ref = state0.clone()
    c_p_ref = torch.empty_like(x)
    ba_p_ref = torch.empty((batch * width, 48), dtype=torch.bfloat16, device=device)
    torch.ops.xllm_ops.causal_conv1d_mtp_verify_with_projection(
        x.transpose(1, 2),
        w,
        s_p_ref.transpose(1, 2),
        write,
        accepted,
        c_p_ref.transpose(1, 2),
        proj_in,
        proj_w,
        ba_p_ref,
        write,
        has_init,
    )
    s_p_got = state0.clone()
    c_p_got = torch.empty_like(x)
    ba_p_got = torch.empty((batch * width, 48), dtype=torch.bfloat16, device=device)
    torch.ops.xllm_ops.causal_conv1d_mtp_verify_with_projection(
        x.transpose(1, 2),
        w,
        s_p_got.transpose(1, 2),
        write,
        accepted,
        c_p_got.transpose(1, 2),
        proj_in,
        proj_w,
        ba_p_got,
        None,
        has_init,
    )
    torch.testing.assert_close(c_p_got, c_p_ref, rtol=0, atol=0)
    torch.testing.assert_close(s_p_got, s_p_ref, rtol=0, atol=0)

    z_x = torch.zeros(1, width, dim, dtype=torch.bfloat16, device=device)
    ones_w = torch.ones(dim, 4, dtype=torch.bfloat16, device=device)
    ones_s = torch.ones(1, width + 2, dim, dtype=torch.bfloat16, device=device)
    idx0 = torch.zeros(1, dtype=torch.int32, device=device)
    acc1 = torch.ones(1, dtype=torch.int64, device=device)
    no_init = torch.zeros(1, dtype=torch.bool, device=device)
    z_out = causal_conv1d_spec_verify(
        z_x, ones_w, ones_s.clone(), idx0.to(torch.int64), acc1, has_initial_state=no_init
    )
    assert torch.equal(z_out, torch.zeros_like(z_out))
    z_c = torch.empty_like(z_x)
    z_ba = torch.empty((width, 48), dtype=torch.bfloat16, device=device)
    torch.ops.xllm_ops.causal_conv1d_mtp_verify_with_projection(
        z_x.transpose(1, 2),
        ones_w,
        ones_s.clone().transpose(1, 2),
        idx0,
        acc1,
        z_c.transpose(1, 2),
        torch.zeros(width, k, dtype=torch.bfloat16, device=device),
        proj_w,
        z_ba,
        None,
        no_init,
    )
    assert torch.equal(z_c, torch.zeros_like(z_c))


@pytest.mark.skipif(not _has_musa(), reason="MUSA required")
def test_p0_qwen4_mul_sigmoid_gate_strided() -> None:
    device = torch.device("musa")
    torch.manual_seed(123)
    rows, heads, head_dim = 12, 12, 256
    q_size = heads * head_dim
    kv_size = 2 * head_dim
    qkv = torch.randn(rows, 2 * q_size + 2 * kv_size, dtype=torch.bfloat16, device=device)
    gate = qkv[:, q_size : 2 * q_size].view(rows, heads, head_dim)
    attn_out = torch.randn(rows, heads, head_dim, dtype=torch.bfloat16, device=device)
    got = torch.ops.xllm_ops.qwen4_mul_sigmoid_gate(attn_out, gate)
    ref = (attn_out * torch.sigmoid(gate)).reshape(rows, q_size)
    torch.testing.assert_close(got, ref, rtol=0, atol=0)


@pytest.mark.skipif(not _has_musa(), reason="MUSA required")
@pytest.mark.parametrize(("pos_ndim", "sel_dtype"), [(1, torch.int32), (2, torch.int64)])
def test_p0_mtp_prepare_draft_step_metadata(pos_ndim: int, sel_dtype: torch.dtype) -> None:
    device = torch.device("musa")
    torch.manual_seed(7)
    num_tokens, batch, steps, max_blocks, page_size = 16, 4, 2, 8, 64
    positions = (
        torch.randint(0, 200, (num_tokens,), dtype=torch.int64, device=device)
        if pos_ndim == 1
        else torch.randint(0, 200, (3, num_tokens), dtype=torch.int64, device=device)
    )
    block_table = torch.randint(0, 100, (num_tokens, max_blocks), dtype=torch.int32, device=device)
    selected_rows = torch.tensor([0, 7, -1, num_tokens - 1], dtype=sel_dtype, device=device)
    max_valid_len = max_blocks * page_size
    lengths = torch.tensor([[1, 65, 1, max_valid_len], [64, 66, 2, max_valid_len]], dtype=torch.int32, device=device)

    selected = selected_rows.clamp_min(0)
    ref_base_pos = positions.index_select(-1, selected)
    ref_table = block_table.index_select(0, selected)
    cache_pos = lengths - 1
    ref_blocks = ref_table.T.gather(0, (cache_pos // page_size).long())
    ref_slots = torch.where(selected_rows >= 0, ref_blocks * page_size + cache_pos % page_size, -1).int()
    ref_cu = torch.arange(batch + 1, device=device, dtype=torch.int32)
    ref_step_pos = torch.stack([ref_base_pos + (i + 1) for i in range(steps)], dim=0)

    got_step_pos, got_table, got_slots, got_cu = torch.ops.xllm_ops.mtp_prepare_draft_step_metadata(
        positions, block_table, selected_rows, lengths, page_size
    )
    torch.testing.assert_close(got_step_pos, ref_step_pos, rtol=0, atol=0)
    torch.testing.assert_close(got_table, ref_table, rtol=0, atol=0)
    torch.testing.assert_close(got_slots, ref_slots, rtol=0, atol=0)
    torch.testing.assert_close(got_cu, ref_cu, rtol=0, atol=0)


@pytest.mark.skipif(not _has_musa(), reason="MUSA required")
def test_p0_mtp_prepare_draft_step_metadata_host_validation() -> None:
    device = torch.device("musa")
    positions_cpu = torch.zeros(4, dtype=torch.int64)
    block_table = torch.zeros((4, 2), dtype=torch.int32, device=device)
    selected_rows = torch.zeros(2, dtype=torch.int32, device=device)
    lengths = torch.ones((1, 2), dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="MUSA tensors"):
        torch.ops.xllm_ops.mtp_prepare_draft_step_metadata(positions_cpu, block_table, selected_rows, lengths, 64)
    positions_musa = positions_cpu.to(device)
    with pytest.raises(RuntimeError, match="same MUSA device"):
        torch.ops.xllm_ops.mtp_prepare_draft_step_metadata(
            positions_musa, block_table.cpu(), selected_rows, lengths, 64
        )
    if torch.musa.device_count() >= 2:
        other = torch.device("musa:1")
        with pytest.raises(RuntimeError, match="same MUSA device"):
            torch.ops.xllm_ops.mtp_prepare_draft_step_metadata(
                positions_musa, block_table.to(other), selected_rows, lengths, 64
            )


@pytest.mark.skipif(not _has_musa(), reason="MUSA required")
def test_p0_bf16_linear_avoid_m1_gemv() -> None:
    from xllm.python_v2.platforms.musa.ops.linear import (
        ColumnParallelLinear,
        RowParallelLinear,
        bf16_linear_avoid_m1_gemv,
        prepare_column_parallel_weight,
    )

    device = torch.device("musa")
    torch.manual_seed(99)
    x = torch.randn(1, 5120, dtype=torch.bfloat16, device=device)
    w = torch.randn(7168, 5120, dtype=torch.bfloat16, device=device) * 0.02
    ref = torch.nn.functional.linear(x, w)
    got_rm = bf16_linear_avoid_m1_gemv(x, w)
    assert got_rm is not None
    torch.testing.assert_close(got_rm, ref, rtol=2e-2, atol=2e-2)
    w_cm = prepare_column_parallel_weight(w.clone())
    got_cm = bf16_linear_avoid_m1_gemv(x, w_cm)
    assert got_cm is not None
    torch.testing.assert_close(got_cm, ref, rtol=2e-2, atol=2e-2)
    out = torch.empty(1, 7168, dtype=torch.bfloat16, device=device)
    ret = bf16_linear_avoid_m1_gemv(x, w_cm, output=out)
    assert ret is out
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    col_default = ColumnParallelLinear(5120, 7168, tp_size=1, dtype=torch.bfloat16, device=device)
    assert col_default._avoid_m1_gemv is False
    col_opt = ColumnParallelLinear(5120, 7168, tp_size=1, dtype=torch.bfloat16, device=device, avoid_m1_gemv=True)
    assert col_opt._avoid_m1_gemv is True
    col_opt.weight.data.copy_(w)
    torch.testing.assert_close(col_opt(x), ref, rtol=2e-2, atol=2e-2)

    row_default = RowParallelLinear(5120, 7168, tp_size=1, dtype=torch.bfloat16, device=device)
    assert row_default._avoid_m1_gemv is False
    row_opt = RowParallelLinear(5120, 7168, tp_size=1, dtype=torch.bfloat16, device=device, avoid_m1_gemv=True)
    assert row_opt._avoid_m1_gemv is True
    row_opt.weight.data.copy_(w)
    torch.testing.assert_close(row_opt.forward_local(x), ref, rtol=2e-2, atol=2e-2)
    row_out = torch.empty(1, 7168, dtype=torch.bfloat16, device=device)
    torch.testing.assert_close(row_opt.forward_local(x, output=row_out), ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not _has_musa(), reason="MUSA required")
def test_p0_gdn_mtp_ckpt_offline_precompile() -> None:
    import os
    import subprocess
    import sys

    script = """
import os, pathlib, tempfile
os.environ["MUSA_VISIBLE_DEVICES"] = ""
os.environ["TVM_FFI_DISABLE_TORCH_C_DLPACK"] = "1"
os.environ["TILELANG_DEFAULT_TARGET"] = '{"kind":"musa","arch":"mp_31"}'
with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as tmp_dir:
    os.environ["TILELANG_CACHE_DIR"] = td
    os.environ["TILELANG_TMP_DIR"] = tmp_dir
    from tilelang.jit.kernel import JITKernel
    from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5Config
    from xllm.python_v2.platforms.musa.ops.tilelang import gdn_mtp_ckpt_fused as mod
    from xllm.python_v2.platforms.musa.ops.tilelang.gated_delta_net import precompile_gdn_recurrence

    profile = {
        "hidden_size": 5120,
        "n_layers": 64,
        "n_heads": 24,
        "n_kv_heads": 4,
        "head_dim": 256,
        "intermediate_size": 17408,
        "vocab_size": 248320,
        "linear_num_value_heads": 48,
        "rope_scaling_mrope_section": (11, 11, 10),
        "rope_scaling_mrope_interleaved": True,
        "tp_size": 2,
    }
    for quant in ("", "fp8"):
        cfg = Qwen3_5Config.from_dict({**profile, "weight_quant_method": quant})
        precompile_gdn_recurrence(cfg, 4, 16)
    sos_before = {p.resolve() for p in pathlib.Path(td).glob("**/executable.so")}
    assert len(sos_before) >= 4, f"Expected >=4 exported executable.so, got {len(sos_before)}"
    for name, fn, args in [
        ("tv32", mod.gdn_mtp_ckpt_tilev_kernel, (4, 8, 24, 32)),
        ("tv64", mod.gdn_mtp_ckpt_tilev_kernel, (4, 8, 24, 64)),
        ("bf16", mod.gdn_mtp_ckpt_norm_bf16_kernel, (4, 8, 24)),
        ("fp8", mod.gdn_mtp_ckpt_norm_fp8_kernel, (4, 8, 24)),
    ]:
        k = fn(*args)
        assert isinstance(k, JITKernel), f"{name} returned {type(k)}, expected JITKernel"
        assert fn.cache_info().hits >= 1, f"{name} missed lru_cache after precompile_gdn_recurrence"
    sos_after = {p.resolve() for p in pathlib.Path(td).glob("**/executable.so")}
    assert sos_after == sos_before, f"Unexpected extra compilations: {sos_after - sos_before}"
"""
    env = {**os.environ, "MUSA_VISIBLE_DEVICES": ""}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, f"Offline precompile failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.skipif(not _has_musa(), reason="MUSA required")
@pytest.mark.parametrize("batch,expected_tv", [(2, None), (3, 32), (5, 32), (6, 64), (10, 64), (11, 128)])
def test_p0_gdn_mtp_ckpt_fused_parity(batch: int, expected_tv: int | None) -> None:
    from xllm.python_v2.platforms.musa.ops.tilelang.fused_gated_norm import (
        fused_gated_norm_fp8_kernel,
        fused_gated_norm_kernel,
    )
    from xllm.python_v2.platforms.musa.ops.tilelang.gdn_mtp_ckpt_fused import (
        gdn_mtp_ckpt_norm_bf16_kernel,
        gdn_mtp_ckpt_norm_fp8_kernel,
        gdn_mtp_ckpt_tilev_kernel,
        select_tile_v,
    )

    assert select_tile_v(batch, 8, 24) == expected_tv
    if expected_tv is None:
        return

    device = torch.device("musa")
    torch.manual_seed(17 + batch)
    T, Hg, H, D = 4, 8, 24, 128
    write_base = max(batch, T)
    pool = write_base + batch * T
    q = torch.randn(batch, T, Hg, D, dtype=torch.bfloat16, device=device) * 0.1
    k = torch.randn(batch, T, Hg, D, dtype=torch.bfloat16, device=device) * 0.1
    v = torch.randn(batch, T, H, D, dtype=torch.bfloat16, device=device) * 0.1
    mixed_qkv = torch.cat((q.reshape(batch * T, -1), k.reshape(batch * T, -1), v.reshape(batch * T, -1)), dim=-1)
    z = torch.randn(batch * T, H, D, dtype=torch.bfloat16, device=device) * 0.1
    a = torch.randn(batch, T, H, dtype=torch.bfloat16, device=device) * 0.1
    b = torch.randn(batch, T, H, dtype=torch.bfloat16, device=device) * 0.1
    A_log = torch.randn(H, dtype=torch.float32, device=device) * 0.1
    dt_bias = torch.randn(H, dtype=torch.float32, device=device) * 0.1
    norm_w = torch.randn(D, dtype=torch.bfloat16, device=device)
    s_init = torch.randn(pool, H, D, D, dtype=torch.float32, device=device) * 0.05
    r_idx = torch.arange(batch, dtype=torch.int32, device=device)
    w_idx = torch.arange(write_base, write_base + batch * T, dtype=torch.int32, device=device).reshape(batch, T)

    # Independent AOT reference: musa_gdn_mtp_verify_ckpt
    s_ref = s_init.clone()
    o_ref = torch.ops.xllm_ops.musa_gdn_mtp_verify_ckpt(
        mixed_qkv, a, b, A_log, dt_bias, s_ref, r_idx, w_idx, D**-0.5
    ).reshape(batch, T, H, D)

    if expected_tv in (32, 64):
        s_got = s_init.clone()
        o_got = torch.empty(batch, T, H, D, dtype=torch.bfloat16, device=device)
        gdn_mtp_ckpt_tilev_kernel(T, Hg, H, expected_tv)(
            q, k, v, A_log, a, dt_bias, b, D**-0.5, s_got, r_idx, w_idx, o_got
        )
        torch.testing.assert_close(o_got, o_ref, rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(s_got, s_ref, rtol=1e-5, atol=1e-5)
    else:
        s_fb = s_init.clone()
        s_ff = s_init.clone()
        n_ref = torch.empty(batch * T, H, D, dtype=torch.bfloat16, device=device)
        n_fb = torch.empty_like(n_ref)
        q_ref = torch.empty(batch * T, H, D, dtype=torch.float8_e4m3fn, device=device)
        sc_ref = torch.empty(batch * T, H, dtype=torch.float32, device=device)
        q_ff = torch.empty_like(q_ref)
        sc_ff = torch.empty_like(sc_ref)
        fused_gated_norm_kernel(H)(o_ref.view(batch * T, H, D), z, norm_w, n_ref, 1e-6)
        fused_gated_norm_fp8_kernel(H)(o_ref.view(batch * T, H, D), z, norm_w, q_ref, sc_ref, 1e-6)
        gdn_mtp_ckpt_norm_bf16_kernel(T, Hg, H)(
            q, k, v, A_log, a, dt_bias, b, D**-0.5, s_fb, r_idx, w_idx, z, norm_w, 1e-6, n_fb
        )
        gdn_mtp_ckpt_norm_fp8_kernel(T, Hg, H)(
            q, k, v, A_log, a, dt_bias, b, D**-0.5, s_ff, r_idx, w_idx, z, norm_w, 1e-6, q_ff, sc_ff
        )
        torch.testing.assert_close(n_fb, n_ref, rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(s_fb, s_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(s_ff, s_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(sc_ff, sc_ref, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(q_ff.float(), q_ref.float(), rtol=1e-1, atol=1.0)


def _tp2_ipc_embed_worker(rank: int, port: int) -> None:
    torch.musa.set_device(rank)
    device = torch.device(f"musa:{rank}")
    dist.init_process_group(
        backend="mccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
        from xllm.python_v2.platforms.musa.ops.distributed.all_reduce_norm import get_tp_all_reduce_norm

        hidden = 5120
        local_h = hidden // 2
        vocab = 256
        distributed.register_group("tp", dist.group.WORLD, device=device)
        comm = get_tp_all_reduce_norm(device, hidden=hidden, tp_size=2, max_rows=128)
        assert comm is not None and comm._gather_bufs is not None
        stream = torch.musa.Stream(device=device)
        with torch.musa.stream(stream):
            torch.manual_seed(100 + rank)
            w_shard = torch.randn(vocab, local_h, dtype=torch.bfloat16, device=device) * 10.0
            w_peers = [torch.empty_like(w_shard) for _ in range(2)]
            dist.all_gather(w_peers, w_shard)
            w_full = torch.cat(w_peers, dim=-1)

            torch.manual_seed(42)
            emb_w = torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.1
            hid_w = torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.1
            eps = 1e-6

            def gemma_norm(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
                xf = x.float()
                return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * (g.float() + 1.0)).to(
                    torch.bfloat16
                )

            for rows in (12, 60, 61, 121):
                ids = (torch.arange(rows, dtype=torch.int32, device=device) * 7 + 3) % vocab
                ids[0] = 0
                ids[-1] = vocab - 1
                carried = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device) * 0.01

                full_emb = torch.nn.functional.embedding(ids.long(), w_full)
                ref_norm = gemma_norm(full_emb, emb_w)
                ref_dual = torch.cat((ref_norm, gemma_norm(carried, hid_w)), dim=-1)

                got_emb = comm.ipc_embed_all_gather(ids, w_shard)
                assert got_emb is not None
                torch.testing.assert_close(got_emb, full_emb, rtol=0, atol=0)

                got_gn = comm.ipc_embed_all_gather_gemma_rmsnorm(ids, w_shard, emb_w, eps)
                assert got_gn is not None
                torch.testing.assert_close(got_gn[1], full_emb, rtol=0, atol=0)
                torch.testing.assert_close(got_gn[0], ref_norm, rtol=1e-2, atol=1e-2)

                got_dual = comm.ipc_embed_all_gather_dual_gemma_rmsnorm_concat(ids, w_shard, carried, emb_w, hid_w, eps)
                assert got_dual is not None
                torch.testing.assert_close(got_dual, ref_dual, rtol=1e-2, atol=1e-2)

                g = torch.musa.MUSAGraph()
                with torch.musa.graph(g, stream=stream, capture_error_mode="relaxed"):
                    g_gn = comm.ipc_embed_all_gather_gemma_rmsnorm(ids, w_shard, emb_w, eps)
                    g_dual = comm.ipc_embed_all_gather_dual_gemma_rmsnorm_concat(
                        ids, w_shard, carried, emb_w, hid_w, eps
                    )
                for _ in range(5):
                    g.replay()
                    torch.testing.assert_close(g_gn[0], ref_norm, rtol=1e-2, atol=1e-2)
                    torch.testing.assert_close(g_gn[1], full_emb, rtol=0, atol=0)
                    torch.testing.assert_close(g_dual, ref_dual, rtol=1e-2, atol=1e-2)
        stream.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _has_musa() or torch.musa.device_count() < 2, reason="2+ MUSA GPUs required")
def test_p0_tp2_ipc_embed_all_gather_and_norms() -> None:
    _run_tp2_worker(_tp2_ipc_embed_worker, timeout_s=90.0, label="TP2 IPC embed test")


def _tp2_ipc_embed_trap_worker(rank: int, port: int, entry: str, bad_tok: int) -> None:
    import torch.distributed as dist

    torch.musa.set_device(rank)
    device = torch.device(f"musa:{rank}")
    dist.init_process_group(
        backend="mccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
        from xllm.python_v2.platforms.musa.ops.distributed.all_reduce_norm import get_tp_all_reduce_norm

        hidden, vocab = 5120, 256
        distributed.register_group("tp", dist.group.WORLD, device=device)
        comm = get_tp_all_reduce_norm(device, hidden=hidden, tp_size=2, max_rows=16)
        assert comm is not None and comm._gather_bufs is not None
        stream = torch.musa.Stream(device=device)
        w_shard = torch.randn(vocab, hidden // 2, dtype=torch.bfloat16, device=device)
        carried = torch.randn(2, hidden, dtype=torch.bfloat16, device=device)
        emb_w = torch.randn(hidden, dtype=torch.bfloat16, device=device)
        hid_w = torch.randn(hidden, dtype=torch.bfloat16, device=device)

        def call(ids: torch.Tensor) -> None:
            if entry == "embed":
                assert comm.ipc_embed_all_gather(ids, w_shard) is not None
            elif entry == "embed_gemma_rmsnorm":
                assert comm.ipc_embed_all_gather_gemma_rmsnorm(ids, w_shard, emb_w, 1e-6) is not None
            else:
                assert (
                    comm.ipc_embed_all_gather_dual_gemma_rmsnorm_concat(ids, w_shard, carried, emb_w, hid_w, 1e-6)
                    is not None
                )

        with torch.musa.stream(stream):
            call(torch.tensor([0, vocab - 1], dtype=torch.int32, device=device))
        stream.synchronize()
        dist.barrier()
        if rank == 0:
            print("READY_FOR_TRAP", flush=True)
        dist.barrier()
        with torch.musa.stream(stream):
            call(torch.tensor([0, bad_tok], dtype=torch.int32, device=device))
        stream.synchronize()
    finally:
        dist.destroy_process_group()


def _trap_subprocess_env(num_gpus: int) -> dict[str, str]:
    env = dict(os.environ)
    raw = env.get("MUSA_VISIBLE_DEVICES", "")
    vis = (
        [s.strip() for s in raw.split(",") if s.strip()] if raw else [str(i) for i in range(torch.musa.device_count())]
    )
    if len(vis) >= num_gpus + 2:
        env["MUSA_VISIBLE_DEVICES"] = ",".join(vis[-num_gpus:])
    return env


@pytest.mark.skipif(not _has_musa(), reason="MUSA required")
@pytest.mark.parametrize(
    "case",
    ["len_zero", "len_overflow", "sel_oob_pos", "sel_oob_bt"],
)
def test_p0_mtp_prepare_draft_step_metadata_device_trap(case: str, tmp_path: Path) -> None:
    import subprocess
    import sys

    script = f"""
import torch, xllm_export  # noqa: F401
device = torch.device("musa")
pos = torch.zeros(4, dtype=torch.int64, device=device)
bt = torch.full((4, 2), 11, dtype=torch.int32, device=device)
sel = torch.tensor([0], dtype=torch.int32, device=device)
lens = torch.tensor([[1]], dtype=torch.int32, device=device)
# Control run: valid inputs must succeed before exercising the invalid case.
torch.ops.xllm_ops.mtp_prepare_draft_step_metadata(pos, bt, sel, lens, 64)
torch.musa.synchronize()
print("READY_FOR_TRAP", flush=True)
case = {case!r}
if case == "len_zero":
    lens = torch.tensor([[0]], dtype=torch.int32, device=device)
elif case == "len_overflow":
    lens = torch.tensor([[129]], dtype=torch.int32, device=device)
elif case == "sel_oob_pos":
    pos = pos[:3]
    sel = torch.tensor([3], dtype=torch.int32, device=device)
elif case == "sel_oob_bt":
    pos = torch.zeros(8, dtype=torch.int64, device=device)
    sel = torch.tensor([4], dtype=torch.int32, device=device)
torch.ops.xllm_ops.mtp_prepare_draft_step_metadata(pos, bt, sel, lens, 64)
torch.musa.synchronize()
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=_trap_subprocess_env(1),
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "READY_FOR_TRAP" in proc.stdout, (
        f"Subprocess failed before trap ({case}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert proc.returncode != 0, f"Expected device trap for {case}, got rc=0"
    err = proc.stderr.lower()
    assert "musa error" in err or "illegal" in err, f"Expected MUSA device error for {case}:\nSTDERR:\n{proc.stderr}"


@pytest.mark.skipif(not _has_musa() or torch.musa.device_count() < 2, reason="2+ MUSA GPUs required")
@pytest.mark.parametrize(
    ("entry", "bad_tok"),
    [
        ("embed", -1),
        ("embed_gemma_rmsnorm", 256),
        ("embed_dual_gemma_rmsnorm_concat", -1),
    ],
)
def test_p0_tp2_ipc_embed_invalid_token_trap(entry: str, bad_tok: int, tmp_path: Path) -> None:
    import subprocess
    import sys

    test_dir = str(Path(__file__).resolve().parent)
    script = (
        "import sys\n"
        f"sys.path.insert(0, {test_dir!r})\n"
        "import torch, xllm_export  # noqa: F401\n"
        "from test_musa_ops import _run_tp2_worker, _tp2_ipc_embed_trap_worker\n"
        f"_run_tp2_worker(_tp2_ipc_embed_trap_worker, {entry!r}, {bad_tok!r}, "
        "timeout_s=60.0, label='TP2 IPC embed trap')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=_trap_subprocess_env(2),
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=75,
    )
    assert "READY_FOR_TRAP" in proc.stdout, (
        f"Subprocess failed before trap ({entry}, {bad_tok}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert proc.returncode != 0, f"Expected device trap for ({entry}, {bad_tok}), got rc=0"
    err = proc.stderr.lower()
    assert "musa error" in err or "illegal" in err, (
        f"Expected MUSA device error for ({entry}, {bad_tok}):\nSTDERR:\n{proc.stderr}"
    )


@pytest.mark.skipif(not _has_musa(), reason="MUSA required")
@pytest.mark.parametrize("shape", [(2, 4, 128), (2, 64)])
def test_p0_rms_norm_gated_device_validation(shape: tuple[int, ...]) -> None:
    d0 = torch.device("musa:0")
    cpu = torch.device("cpu")
    hidden = shape[-1]

    def _make_inputs(
        x_dev: torch.device, w_dev: torch.device, z_dev: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.randn(shape, dtype=torch.bfloat16, device=x_dev),
            torch.ones(hidden, dtype=torch.bfloat16, device=w_dev),
            torch.randn(shape, dtype=torch.bfloat16, device=z_dev),
        )

    # Positive sanity check on musa:0.
    x, w, z = _make_inputs(d0, d0, d0)
    out = torch.ops.xllm_ops.rms_norm_gated(x, w, z, 1e-6)
    torch.musa.synchronize()
    assert out.shape == shape and out.device == d0

    # CPU/MUSA mixed and all-CPU inputs must fail synchronously before kernel launch.
    invalid_combos = [
        (d0, cpu, d0),
        (d0, d0, cpu),
        (cpu, d0, d0),
        (cpu, cpu, cpu),
    ]
    if torch.musa.device_count() >= 2:
        d1 = torch.device("musa:1")
        invalid_combos.extend(
            [
                (d0, d1, d0),
                (d0, d0, d1),
            ]
        )

    for x_dev, w_dev, z_dev in invalid_combos:
        x_bad, w_bad, z_bad = _make_inputs(x_dev, w_dev, z_dev)
        if x_dev.type == "cpu" and w_dev.type == "cpu" and z_dev.type == "cpu":
            # xllm_ops::rms_norm_gated is registered only on PrivateUse1, so all-CPU inputs fail in dispatch.
            with pytest.raises(NotImplementedError, match="CPU"):
                torch.ops.xllm_ops.rms_norm_gated(x_bad, w_bad, z_bad, 1e-6)
        elif x_dev.type == "cpu":
            with pytest.raises(RuntimeError, match="must be a MUSA tensor"):
                torch.ops.xllm_ops.rms_norm_gated(x_bad, w_bad, z_bad, 1e-6)
        else:
            with pytest.raises(RuntimeError, match="same MUSA device"):
                torch.ops.xllm_ops.rms_norm_gated(x_bad, w_bad, z_bad, 1e-6)

    # Verify the device remains clean and usable after rejected calls.
    torch.musa.synchronize()
    out_after = torch.ops.xllm_ops.rms_norm_gated(x, w, z, 1e-6)
    torch.musa.synchronize()
    assert out_after.shape == shape and out_after.device == d0


@pytest.mark.skipif(not _has_musa(), reason="MUSA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_p0_rms_norm_gated_broadcast_gate(dtype: torch.dtype) -> None:
    device = torch.device("musa:0")
    x = torch.randn((2, 64), dtype=dtype, device=device)
    weight = torch.ones(64, dtype=dtype, device=device)
    z_single = torch.randn((1, 64), dtype=dtype, device=device)
    z_expanded = z_single.expand(2, 64).contiguous()

    out_broadcast = torch.ops.xllm_ops.rms_norm_gated(x, weight, z_single, 1e-6)
    out_expanded = torch.ops.xllm_ops.rms_norm_gated(x, weight, z_expanded, 1e-6)
    torch.musa.synchronize()

    assert out_broadcast.shape == out_expanded.shape == (2, 64)
    assert out_broadcast.dtype == out_expanded.dtype == dtype
    assert out_broadcast.device == out_expanded.device == device
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out_broadcast, out_expanded, rtol=tol, atol=tol)


@pytest.mark.skipif(not _has_musa(), reason="MUSA required")
def test_musa_gather_rows_by_ptr_and_multicta_metadata() -> None:
    if not _has_musa():
        pytest.skip("MUSA required")
    device = torch.device("musa:0")
    hidden = 5120
    row_bytes = hidden * 2  # bf16
    placeholder = torch.randn((1, hidden), device=device, dtype=torch.bfloat16)
    sources = [
        torch.randn((k, hidden), device=device, dtype=torch.bfloat16)
        for k in (1, 2, 3, 4, 2, 1, 4, 3, 2, 4, 1, 3, 4, 2, 3, 4)
    ]
    ref_rows = []
    ptrs = []
    for s in sources:
        pad = 4 - s.shape[0]
        for _ in range(pad):
            ref_rows.append(placeholder[0])
            ptrs.append(placeholder.data_ptr())
        for j in range(s.shape[0]):
            ref_rows.append(s[j])
            ptrs.append(s.data_ptr() + j * row_bytes)
    row_ptrs = torch.tensor(ptrs, device=device, dtype=torch.int64)
    out = torch.empty((len(ptrs), hidden), device=device, dtype=torch.bfloat16)
    torch.ops.xllm_ops.musa_gather_rows_by_ptr(row_ptrs, out, row_bytes)
    expected = torch.stack(ref_rows, dim=0)
    assert torch.equal(out, expected)

    # Multi-CTA block_table copy test (B=16, src_bt_cols=320, dst_bt_cols=512)
    b, width, src_cols, dst_cols = 16, 4, 320, 512
    src_ids = torch.randint(0, 1000, (b * width,), device=device, dtype=torch.int32)
    dst_ids = torch.full((b * width,), -9, device=device, dtype=torch.int32)
    src_pos = torch.randint(0, 20000, (3, b * width), device=device, dtype=torch.int32)
    dst_pos = torch.full((3, b * width), -9, device=device, dtype=torch.int32)
    src_bt = torch.randint(0, 7000, (b, src_cols), device=device, dtype=torch.int32)
    dst_bt = torch.full((b, dst_cols), -9, device=device, dtype=torch.int32)
    src_slots = torch.randint(0, 7000 * 64, (b * width,), device=device, dtype=torch.int32)
    dst_slots = torch.full((b * width,), -9, device=device, dtype=torch.int32)
    src_kv = torch.randint(10, 20000, (b,), device=device, dtype=torch.int32)
    dst_kv = torch.full((b,), -9, device=device, dtype=torch.int32)
    torch.ops.xllm_ops.musa_update_decode_graph_metadata(
        src_ids,
        src_pos,
        src_bt,
        src_slots,
        src_kv,
        dst_ids,
        dst_pos,
        dst_bt,
        dst_slots,
        dst_kv,
        width,
        True,
    )
    assert torch.equal(dst_ids, src_ids)
    assert torch.equal(dst_pos, src_pos)
    assert torch.equal(dst_slots, src_slots)
    assert torch.equal(dst_kv, src_kv)
    assert torch.equal(dst_bt[:, :src_cols], src_bt)
    assert torch.all(dst_bt[:, src_cols:] == -9)


def test_p1a_decode_metadata_fa3_updater_and_target_greedy() -> None:
    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.model_executor.model_output import ModelOutput as V2ModelOutput
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
    from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM
    from xllm.python_v2.platforms.musa.ops.attention.fa3_kernels import (
        get_fa3_scheduler_metadata,
        make_fa3_scheduler_updater,
    )

    device = torch.device("musa:0")
    cap_reqs, act_reqs, width = 8, 3, 4
    cap_tok, act_tok = cap_reqs * width, act_reqs * width
    # 1. musa_update_decode_graph_metadata (2D mRoPE positions + MTP selected + GDN verify)
    src_ids = torch.arange(10, 10 + act_tok, dtype=torch.int32, device=device)
    dst_ids = torch.full((cap_tok,), 99, dtype=torch.int32, device=device)
    src_pos = torch.arange(3 * act_tok, dtype=torch.int64, device=device).view(3, act_tok)
    dst_pos = torch.full((3, cap_tok), 99, dtype=torch.int64, device=device)
    src_bt = torch.arange(act_reqs * 4, dtype=torch.int32, device=device).view(act_reqs, 4) + 1
    dst_bt = torch.full((cap_reqs, 8), 7, dtype=torch.int32, device=device)
    src_slots = torch.arange(100, 100 + act_tok, dtype=torch.int32, device=device)
    dst_slots = torch.full((cap_tok,), 55, dtype=torch.int32, device=device)
    src_kv = torch.tensor([12, 24, 36], dtype=torch.int32, device=device)
    dst_kv = torch.full((cap_reqs,), 77, dtype=torch.int32, device=device)
    src_sel = torch.tensor([3, 7, 11], dtype=torch.int32, device=device)
    dst_sel = torch.full((cap_reqs,), 99, dtype=torch.int64, device=device)
    gdn_r = torch.tensor([0, 2, 5], dtype=torch.int32, device=device)
    gdn_w = torch.tensor([1, 2, 0], dtype=torch.int32, device=device)
    gdn_a = torch.tensor([0, 3, 9], dtype=torch.int32, device=device)
    out_r = torch.empty(cap_reqs, dtype=torch.int32, device=device)
    out_w = torch.empty(cap_reqs, dtype=torch.int32, device=device)
    out_init = torch.empty(cap_reqs, dtype=torch.bool, device=device)
    out_ckpt_r = torch.empty(cap_reqs, dtype=torch.int32, device=device)
    out_conv64 = torch.empty(cap_reqs, dtype=torch.int64, device=device)
    out_acc64 = torch.empty(cap_reqs, dtype=torch.int64, device=device)
    out_conv32 = torch.empty(cap_reqs, dtype=torch.int32, device=device)
    out_ckpt_w = torch.empty((cap_reqs, width), dtype=torch.int32, device=device)
    torch.ops.xllm_ops.musa_update_decode_graph_metadata(
        src_ids,
        src_pos,
        src_bt,
        src_slots,
        src_kv,
        dst_ids,
        dst_pos,
        dst_bt,
        dst_slots,
        dst_kv,
        width,
        True,
        src_sel,
        dst_sel,
        gdn_r,
        gdn_w,
        gdn_a,
        width,
        out_r,
        out_w,
        out_init,
        out_ckpt_r,
        out_conv64,
        out_acc64,
        out_conv32,
        out_ckpt_w,
    )
    torch.musa.synchronize()
    assert torch.equal(dst_ids[:act_tok], src_ids) and torch.all(dst_ids[act_tok:] == 0)
    assert torch.equal(dst_pos[:, :act_tok], src_pos) and torch.all(dst_pos[:, act_tok:] == 0)
    assert torch.equal(dst_bt[:act_reqs, :4], src_bt) and torch.all(dst_bt[act_reqs:] == 0)
    assert torch.equal(dst_slots[:act_tok], src_slots) and torch.all(dst_slots[act_tok:] == -1)
    assert torch.equal(dst_kv[:act_reqs], src_kv) and torch.all(dst_kv[act_reqs:] == width)
    assert dst_sel[:act_reqs].tolist() == [3, 7, 11] and torch.all(dst_sel[act_reqs:] == -1)
    assert out_init[:act_reqs].tolist() == [False, True, True]
    assert out_ckpt_r[:act_reqs].tolist() == [0, 2 * width + 2, -1]
    assert out_conv32[:act_reqs].tolist() == [1, 2, -1] and torch.all(out_conv32[act_reqs:] == -1)
    assert out_acc64[:act_reqs].tolist() == [1, 3, 4] and torch.all(out_acc64[act_reqs:] == 1)

    # 2. In-place FA3 scheduler updater + MUSA Graph capture/replay with changing kv_lens
    kv_buf = torch.full((16,), 128, dtype=torch.int32, device=device)
    ref_sched = get_fa3_scheduler_metadata(
        batch_size=16,
        max_seqlen_q=1,
        max_seqlen_k=4096,
        num_heads_q=12,
        num_heads_kv=2,
        headdim=256,
        headdim_v=256,
        kv_seq_lens=kv_buf,
        qkv_dtype=torch.bfloat16,
        page_size=64,
        causal=True,
        num_splits=0,
    )
    updater = make_fa3_scheduler_updater(
        batch_size=16,
        max_seqlen_q=1,
        max_seqlen_k=4096,
        num_heads_q=12,
        num_heads_kv=2,
        headdim=256,
        headdim_v=256,
        qkv_dtype=torch.bfloat16,
        page_size=64,
        causal=True,
        num_splits=0,
    )
    out_sched = torch.empty_like(ref_sched)
    stream = torch.musa.Stream(device=device)
    with torch.musa.stream(stream):
        updater(kv_buf, out_sched, None, None)
    stream.synchronize()
    assert torch.equal(out_sched, ref_sched)
    g = torch.musa.MUSAGraph()
    with torch.musa.stream(stream), torch.musa.graph(g, stream=stream, capture_error_mode="relaxed"):
        updater(kv_buf, out_sched, None, None)
    stream.synchronize()
    kv_buf.copy_(torch.arange(64, 64 + 16 * 128, 128, dtype=torch.int32, device=device))
    with torch.musa.stream(stream):
        g.replay()
    stream.synchronize()
    ref2 = get_fa3_scheduler_metadata(
        batch_size=16,
        max_seqlen_q=1,
        max_seqlen_k=4096,
        num_heads_q=12,
        num_heads_kv=2,
        headdim=256,
        headdim_v=256,
        kv_seq_lens=kv_buf,
        qkv_dtype=torch.bfloat16,
        page_size=64,
        causal=True,
        num_splits=0,
    )
    assert torch.equal(out_sched, ref2)

    # 3. Target Verify Graph emits V2ModelOutput with precomputed_greedy_tokens
    obj = object.__new__(Qwen3_5ForCausalLM)
    torch.nn.Module.__init__(obj)
    obj.cfg = Qwen3_5Config(
        hidden_size=16,
        intermediate_size=32,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        vocab_size=64,
        layer_types=("full_attention",),
        tp_size=1,
        tp_rank=0,
    )
    obj.lm_head = torch.nn.Linear(16, 64, bias=False, device=device, dtype=torch.bfloat16)
    obj.lm_head.tp_size = 1
    hidden = torch.randn(8, 16, device=device, dtype=torch.bfloat16)
    obj.model = lambda *_args: hidden
    pa_verify = PagedAttentionMetadata(
        {}, dst_slots, dst_bt, dst_kv, src_ids, (4, 4), None, 4, 128, False, True, precompute_verify_greedy=True
    )
    pa_verify_non_greedy = PagedAttentionMetadata(
        {}, dst_slots, dst_bt, dst_kv, src_ids, (4, 4), None, 4, 128, False, True, precompute_verify_greedy=False
    )
    pa_draft = PagedAttentionMetadata(
        {}, dst_slots, dst_bt, dst_kv, src_ids, (1, 1), None, 1, 128, False, True, precompute_verify_greedy=True
    )
    with set_forward_context(ForwardContext({PagedAttentionMetadata: pa_verify})):
        out_verify = obj.forward(src_ids[:8], src_pos[:, :8])
    assert isinstance(out_verify, V2ModelOutput)
    assert out_verify.aux_hidden_states is hidden
    assert torch.equal(out_verify.precomputed_greedy_tokens, obj.tp_greedy_tokens(hidden))
    aux = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
    obj.model = lambda *_args: (hidden, aux)
    with set_forward_context(ForwardContext({PagedAttentionMetadata: pa_verify})):
        out_tup = obj.forward(src_ids[:8], src_pos[:, :8])
    assert isinstance(out_tup, V2ModelOutput) and out_tup.aux_hidden_states is aux
    assert torch.equal(out_tup.precomputed_greedy_tokens, obj.tp_greedy_tokens(hidden))
    with set_forward_context(ForwardContext({PagedAttentionMetadata: pa_verify_non_greedy})):
        assert obj.forward(src_ids[:8], src_pos[:, :8]) == (hidden, aux)
    with set_forward_context(ForwardContext({PagedAttentionMetadata: pa_draft})):
        assert obj.forward(src_ids[:2], src_pos[:, :2]) == (hidden, aux)


def test_mtp_draft_replay_critical_length_and_sampling_validation() -> None:
    from types import SimpleNamespace

    from xllm.python_v2.model_executor.input_batch import InputBatch
    from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
    from xllm.python_v2.platforms.musa.execution_metadatas.mtp_draft_metadata import (
        MtpDraftMetadata,
        MtpDraftMetadataBuilder,
    )

    builder = MtpDraftMetadataBuilder(num_steps=2, max_model_len=64)
    builder._page_size = 16

    def make_batch(sel: torch.Tensor, *, greedy: bool = True, return_confidence: bool = False) -> InputBatch:
        sampling = SimpleNamespace(
            parameters=SimpleNamespace(selected_token_idxes=sel),
            num_draft_steps=2,
            is_unconstrained_greedy=greedy,
            return_confidence=return_confidence,
        )
        return InputBatch(
            input_ids=torch.zeros(3, dtype=torch.int32),
            positions=torch.zeros(3, dtype=torch.int32),
            num_reqs=3,
            num_tokens=3,
            num_scheduled_tokens=(1, 1, 1),
            num_computed_tokens=(15, 15, 15),
            query_start_loc=(0, 1, 2, 3),
            is_prefilling=(False, False, False),
            num_tokens_after_padding=3,
            sampling=sampling,
        )

    def make_meta(bt_cols: int, lengths: tuple[int, ...]) -> AttentionMetadataView:
        return AttentionMetadataView(
            slot_mapping=torch.zeros(3, dtype=torch.int32),
            block_table=torch.zeros((3, bt_cols), dtype=torch.int32),
            kv_seq_lens=torch.tensor(lengths, dtype=torch.int32),
            kv_seq_lens_host_values=lengths,
        )

    # Persistent table is wide (4 cols), matching a normal capture.
    persistent = MtpDraftMetadata(selected_rows=torch.full((1,), -1, dtype=torch.int64), num_steps=2, max_seq_len=64)
    sel = torch.tensor([2], dtype=torch.int32)
    valid_batch = make_batch(sel)

    # Critical length: page_size=16, length=16, steps=2 -> needs 17 slots > 1 col (16).
    narrow_meta = make_meta(bt_cols=1, lengths=(16, 1, 1))
    with pytest.raises(ValueError, match="cover every draft step"):
        builder.update_persistent(persistent, valid_batch, narrow_meta)
    with pytest.raises(ValueError, match="cover every draft step"):
        builder.prepare_fused_update(persistent, valid_batch, narrow_meta, torch.device("cpu"))

    # Model max length exceeded (64 + 2 - 1 = 65 > 64) even with wide block table.
    overflow_meta = make_meta(bt_cols=8, lengths=(64, 1, 1))
    with pytest.raises(ValueError, match="cover every draft step"):
        builder.prepare_fused_update(persistent, valid_batch, overflow_meta, torch.device("cpu"))

    # Non-greedy or return_confidence must be rejected on fused update as well.
    ok_meta = make_meta(bt_cols=2, lengths=(16, 1, 1))
    with pytest.raises(ValueError, match="unconstrained greedy"):
        builder.prepare_fused_update(persistent, make_batch(sel, greedy=False), ok_meta, torch.device("cpu"))
    with pytest.raises(ValueError, match="unconstrained greedy"):
        builder.prepare_fused_update(persistent, make_batch(sel, return_confidence=True), ok_meta, torch.device("cpu"))

    # Valid input passes both paths.
    fused = builder.prepare_fused_update(persistent, valid_batch, ok_meta, torch.device("cpu"))
    assert fused is not None and fused[0] is sel and fused[1] is persistent.selected_rows
    builder.update_persistent(persistent, valid_batch, ok_meta)
    assert persistent.selected_rows.tolist() == [2]


@pytest.mark.skipif(not _has_musa(), reason="MUSA required")
def test_musa_graph_runner_mtp_draft_critical_length_replay() -> None:
    from types import SimpleNamespace

    from xllm.python_v2.model_executor.input_batch import InputBatch
    from xllm.python_v2.model_executor.model_input import ModelInput
    from xllm.python_v2.model_executor.model_output import ModelOutput as V2ModelOutput
    from xllm.python_v2.model_executor.runner import RunnerConfig
    from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
    from xllm.python_v2.platforms.musa.execution_metadatas.mtp_draft_metadata import (
        MtpDraftMetadataBuilder,
    )
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import (
        PagedAttentionMetadataBuilder,
    )
    from xllm.python_v2.platforms.musa.ops.cache import LayerCache
    from xllm.python_v2.platforms.musa.runners.musa_graph import MusaGraphRunner

    device = torch.device("musa:0")
    page_size = 16
    pa_builder = PagedAttentionMetadataBuilder.from_config(
        {
            "n_layers": 1,
            "layer_types": ("full_attention",),
            "n_kv_heads": 1,
            "n_heads": 2,
            "head_dim": 16,
            "tp_size": 1,
            "query_width": 1,
            "max_position_embeddings": 64,
        }
    )
    assert pa_builder is not None
    key = torch.zeros((8, page_size, 1, 16), dtype=torch.bfloat16, device=device)
    pa_builder.bind_kv_caches([LayerCache(key=key, value=key.clone())])
    pa_builder._build_graph_scheduler = lambda *_args, **_kwargs: None  # type: ignore[method-assign]

    mtp_builder = MtpDraftMetadataBuilder(num_steps=2, max_model_len=64)
    mtp_builder.bind_kv_caches([LayerCache(key=key, value=key.clone())])

    class _DummyDraftModel(torch.nn.Module):
        def can_execute_graph(self, inputs: ModelInput) -> bool:
            del inputs
            return True

        def forward(
            self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
        ) -> V2ModelOutput:
            del positions, input_embedding
            return V2ModelOutput(hidden_states=input_ids.to(dtype=torch.bfloat16).unsqueeze(-1))

    class _FakeGraph:
        def replay(self) -> None:
            pass

        def reset(self) -> None:
            pass

    runner = MusaGraphRunner(
        _DummyDraftModel(),
        [pa_builder, mtp_builder],
        RunnerConfig(
            device=device,
            enable_graph=True,
            max_seqs_per_batch=3,
            graph_capture_sizes=(3,),
            query_width=1,
        ),
        capture=lambda fn: (_FakeGraph(), fn()),
    )

    def make_inputs(
        *,
        bt_cols: int,
        lengths: tuple[int, ...],
        greedy: bool = True,
        return_confidence: bool = False,
    ) -> ModelInput:
        ids = torch.zeros(3, dtype=torch.int32, device=device)
        pos = torch.zeros(3, dtype=torch.int32, device=device)
        sel = torch.tensor([2], dtype=torch.int32, device=device)
        sampling = SimpleNamespace(
            parameters=SimpleNamespace(selected_token_idxes=sel),
            num_draft_steps=2,
            is_unconstrained_greedy=greedy,
            return_confidence=return_confidence,
        )
        batch = InputBatch(
            input_ids=ids,
            positions=pos,
            num_reqs=3,
            num_tokens=3,
            num_scheduled_tokens=(1, 1, 1),
            num_computed_tokens=tuple(x - 1 for x in lengths),
            query_start_loc=(0, 1, 2, 3),
            is_prefilling=(False, False, False),
            num_tokens_after_padding=3,
            sampling=sampling,
        )
        meta = AttentionMetadataView(
            slot_mapping=torch.zeros(3, dtype=torch.int32, device=device),
            block_table=torch.zeros((3, bt_cols), dtype=torch.int32, device=device),
            kv_seq_lens=torch.tensor(lengths, dtype=torch.int32, device=device),
            kv_seq_lens_host_values=lengths,
        )
        return ModelInput(input_ids=ids, positions=pos, input_batch=batch, metadata=meta)

    # Capture with a wide 4-column block table.
    runner.warmup(make_inputs(bt_cols=4, lengths=(10, 1, 1)))
    # Replay through MusaGraphRunner fused-update path with critical length (16 + 2 - 1 = 17 > 16).
    with pytest.raises(ValueError, match="cover every draft step"):
        runner.execute(make_inputs(bt_cols=1, lengths=(16, 1, 1)))
    with pytest.raises(ValueError, match="unconstrained greedy"):
        runner.execute(make_inputs(bt_cols=4, lengths=(16, 1, 1), greedy=False))
    with pytest.raises(ValueError, match="unconstrained greedy"):
        runner.execute(make_inputs(bt_cols=4, lengths=(16, 1, 1), return_confidence=True))


@pytest.mark.skipif(not _has_musa(), reason="MUSA required")
def test_musa_update_decode_graph_metadata_host_validation() -> None:
    device = torch.device("musa:0")
    op = torch.ops.xllm_ops.musa_update_decode_graph_metadata

    src_ids = torch.zeros(4, dtype=torch.int32, device=device)
    dst_ids = torch.zeros(8, dtype=torch.int32, device=device)
    src_pos = torch.zeros(4, dtype=torch.int32, device=device)
    dst_pos = torch.zeros(8, dtype=torch.int32, device=device)
    src_bt = torch.zeros((1, 4), dtype=torch.int32, device=device)
    dst_bt_short = torch.zeros((1, 4), dtype=torch.int32, device=device)
    dst_bt_ok = torch.zeros((2, 4), dtype=torch.int32, device=device)
    src_slots = torch.zeros(4, dtype=torch.int32, device=device)
    dst_slots = torch.zeros(8, dtype=torch.int32, device=device)
    src_kv = torch.ones(1, dtype=torch.int32, device=device)
    dst_kv = torch.ones(2, dtype=torch.int32, device=device)

    # 1. clear_block_table_tail=True with active_reqs=1, cap_reqs=2, dst_bt rows=1 -> must reject.
    with pytest.raises(RuntimeError, match="bt_rows"):
        op(src_ids, src_pos, src_bt, src_slots, src_kv, dst_ids, dst_pos, dst_bt_short, dst_slots, dst_kv, 4, True)

    # 2. Non-contiguous tensor rejected.
    non_contig = torch.zeros((4, 2), dtype=torch.int32, device=device)[:, 0]
    with pytest.raises(RuntimeError, match="contiguous"):
        op(non_contig, src_pos, src_bt, src_slots, src_kv, dst_ids, dst_pos, dst_bt_ok, dst_slots, dst_kv, 4, True)

    # 3. CPU tensor mixed with MUSA tensor rejected.
    cpu_ids = torch.zeros(4, dtype=torch.int32, device="cpu")
    with pytest.raises(RuntimeError, match="MUSA"):
        op(cpu_ids, src_pos, src_bt, src_slots, src_kv, dst_ids, dst_pos, dst_bt_ok, dst_slots, dst_kv, 4, True)

    # 4. Undersized GDN outputs (including dst_gdn_ckpt_write) rejected before launch.
    g_src = torch.zeros(1, dtype=torch.int32, device=device)
    g_dst_w = torch.zeros(2, dtype=torch.int32, device=device)
    g_init_bad = torch.zeros(1, dtype=torch.bool, device=device)
    g_init_ok = torch.zeros(2, dtype=torch.bool, device=device)
    g_ckpt_r = torch.zeros(2, dtype=torch.int32, device=device)
    g_conv64 = torch.zeros(2, dtype=torch.int64, device=device)
    g_acc64 = torch.zeros(2, dtype=torch.int64, device=device)
    g_ckpt_w_bad = torch.zeros((2, 3), dtype=torch.int32, device=device)
    g_ckpt_w_short_1d = torch.zeros(7, dtype=torch.int32, device=device)

    with pytest.raises(RuntimeError, match="gdn_cap"):
        op(
            src_ids,
            src_pos,
            src_bt,
            src_slots,
            src_kv,
            dst_ids,
            dst_pos,
            dst_bt_ok,
            dst_slots,
            dst_kv,
            4,
            True,
            None,
            None,
            g_src,
            g_src,
            g_src,
            4,
            None,
            g_dst_w,
            g_init_bad,
            g_ckpt_r,
            g_conv64,
            g_acc64,
            None,
            None,
        )
    with pytest.raises(RuntimeError, match="dst_gdn_ckpt_write"):
        op(
            src_ids,
            src_pos,
            src_bt,
            src_slots,
            src_kv,
            dst_ids,
            dst_pos,
            dst_bt_ok,
            dst_slots,
            dst_kv,
            4,
            True,
            None,
            None,
            g_src,
            g_src,
            g_src,
            4,
            None,
            g_dst_w,
            g_init_ok,
            g_ckpt_r,
            g_conv64,
            g_acc64,
            None,
            g_ckpt_w_bad,
        )
    with pytest.raises(RuntimeError, match="dst_gdn_ckpt_write"):
        op(
            src_ids,
            src_pos,
            src_bt,
            src_slots,
            src_kv,
            dst_ids,
            dst_pos,
            dst_bt_ok,
            dst_slots,
            dst_kv,
            4,
            True,
            None,
            None,
            g_src,
            g_src,
            g_src,
            4,
            None,
            g_dst_w,
            g_init_ok,
            g_ckpt_r,
            g_conv64,
            g_acc64,
            None,
            g_ckpt_w_short_1d,
        )


@pytest.mark.skipif(not _has_musa(), reason="MUSA required")
def test_qwen3_5_verify_greedy_graph_variant_projection_count() -> None:
    from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
    from xllm.python_v2.model_executor.input_batch import InputBatch
    from xllm.python_v2.model_executor.model_input import ModelInput
    from xllm.python_v2.model_executor.model_output import ModelOutput as V2ModelOutput
    from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
    from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
    from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM

    device = torch.device("musa:0")
    obj = object.__new__(Qwen3_5ForCausalLM)
    torch.nn.Module.__init__(obj)
    obj.cfg = Qwen3_5Config(
        hidden_size=16,
        intermediate_size=32,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        vocab_size=64,
        layer_types=("full_attention",),
        tp_size=1,
        tp_rank=0,
    )
    obj.lm_head = torch.nn.Linear(16, 64, bias=False, device=device, dtype=torch.bfloat16)
    obj.lm_head.tp_size = 1
    hidden = torch.randn(8, 16, device=device, dtype=torch.bfloat16)
    aux = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
    obj.model = lambda *_args: (hidden, aux)

    calls = 0
    orig_greedy = obj.tp_greedy_tokens

    def spy_greedy(h: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return orig_greedy(h)

    obj.tp_greedy_tokens = spy_greedy  # type: ignore[method-assign]

    ids = torch.zeros(8, dtype=torch.int32, device=device)
    pos = torch.zeros(8, dtype=torch.int32, device=device)
    batch = InputBatch(
        input_ids=ids,
        positions=pos,
        num_reqs=2,
        num_tokens=8,
        num_scheduled_tokens=(4, 4),
        num_computed_tokens=(4, 4),
        query_start_loc=(0, 4, 8),
        is_prefilling=(False, False),
        num_tokens_after_padding=8,
    )

    def make_inputs(precompute: bool) -> ModelInput:
        meta = AttentionMetadataView(
            slot_mapping=torch.zeros(8, dtype=torch.int32, device=device),
            block_table=torch.zeros((2, 2), dtype=torch.int32, device=device),
            kv_seq_lens=torch.full((2,), 8, dtype=torch.int32, device=device),
            is_spec_verify=True,
            precompute_verify_greedy=precompute,
        )
        return ModelInput(input_ids=ids, positions=pos, input_batch=batch, metadata=meta)

    pa = PagedAttentionMetadata(
        {},
        torch.zeros(8, dtype=torch.int32, device=device),
        torch.zeros((2, 2), dtype=torch.int32, device=device),
        torch.full((2,), 8, dtype=torch.int32, device=device),
        torch.tensor([0, 4, 8], dtype=torch.int32, device=device),
        (4, 4),
        None,
        4,
        128,
        False,
        True,
    )
    contexts: dict[type[object], object] = {PagedAttentionMetadata: pa}

    assert obj.graph_variant(make_inputs(False)) == 0
    assert obj.graph_variant(make_inputs(True)) == 1

    # Non-greedy verify variant (0): must NOT call tp_greedy_tokens.
    obj.prepare_graph_inputs(ids, contexts, 0)
    with set_forward_context(ForwardContext(contexts)):
        out0 = obj.forward(ids, pos)
    assert out0 == (hidden, aux)
    assert calls == 0

    # Greedy verify variant (1): calls tp_greedy_tokens exactly once.
    obj.prepare_graph_inputs(ids, contexts, 1)
    with set_forward_context(ForwardContext(contexts)):
        out1 = obj.forward(ids, pos)
    assert isinstance(out1, V2ModelOutput)
    assert out1.precomputed_greedy_tokens is not None
    assert calls == 1
