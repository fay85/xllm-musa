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

"""Adjacent-pair 3D RoPE for Qwen-Image on MUSA."""

from __future__ import annotations

from collections.abc import Callable

import torch
import triton
import triton.language as tl

from xllm.python_v2.platforms.musa.ops.triton import ensure_triton_cache_dir

__all__ = [
    "apply_interleaved_rope",
    "fused_qk_norm_rope",
    "fused_qk_norm_rope_pack",
    "unpack_qkv_with_prefix",
    "validate_packed_qkv",
]


def _check_tensor(
    name: str, tensor: torch.Tensor, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype = torch.bfloat16
) -> None:
    if tensor.shape != shape or tensor.dtype != dtype or tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous with shape {shape}, dtype {dtype} on {device}")


def _validate_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, trailing: tuple[int, ...]) -> None:
    if x.device.type != "musa" or x.ndim != 2 + len(trailing) or not 0 < x.numel() < 2**31:
        raise ValueError("RoPE requires a nonempty MUSA input with signed int32 offsets and the expected rank")
    tokens = x.shape[1]
    _check_tensor("RoPE input", x, (1, tokens, *trailing), x.device)
    _check_tensor("cos", cos, (tokens, 64), x.device, torch.float32)
    _check_tensor("sin", sin, (tokens, 64), x.device, torch.float32)


def _validate_projection(
    qkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> None:
    _validate_rope(qkv, cos, sin, (3 * 4096,))
    _check_tensor("q_weight", q_weight, (128,), qkv.device)
    _check_tensor("k_weight", k_weight, (128,), qkv.device)


@triton.jit
def _rotate_pairs(
    x: tl.tensor,
    cos: tl.tensor,
    sin: tl.tensor,
    out: tl.tensor,
    heads: tl.constexpr,
    pairs: tl.constexpr,
    block: tl.constexpr,
) -> None:
    index = tl.program_id(0) * block + tl.arange(0, block)
    # Each token shares one row of frequencies across its attention heads.
    freq = index // (heads * pairs) * pairs + index % pairs
    c = tl.load(cos + freq)
    s = tl.load(sin + freq)
    even = tl.load(x + 2 * index).to(tl.float32)
    odd = tl.load(x + 2 * index + 1).to(tl.float32)
    tl.store(out + 2 * index, even * c - odd * s)
    tl.store(out + 2 * index + 1, even * s + odd * c)


def apply_interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate contiguous [1, S, 32, 128] inputs with FP32 [S, 64] tables."""
    _validate_rope(x, cos, sin, (32, 128))
    block = 512
    # Each token has exactly four full blocks. No tail mask or length specialization.
    out = torch.empty_like(x)
    grid = (x.numel() // (2 * block),)
    # Keep the separate FP32 rounding of the reference multiply and add.
    ensure_triton_cache_dir()
    with torch.musa.device(x.device):
        _rotate_pairs[grid](x, cos, sin, out, x.shape[2], x.shape[3] // 2, block, enable_fp_fusion=False)
    return out


@triton.jit(do_not_specialize=["target_tokens", "prefix_tokens"])
def _qk_norm_rope(
    qkv: tl.tensor,
    q_weight: tl.tensor,
    k_weight: tl.tensor,
    cos: tl.tensor,
    sin: tl.tensor,
    out: tl.tensor,
    eps: tl.constexpr,
    heads_per_program: tl.constexpr,
    local_heads: tl.constexpr,
    target_tokens: tl.tensor,
    prefix_tokens: tl.tensor,
) -> None:
    row = tl.program_id(0) * heads_per_program + tl.arange(0, heads_per_program)
    token = row // 64
    head = row % 64
    dim = tl.arange(0, 128)
    # Read only Q and K from each token's packed [Q, K, V] projection.
    offset = (token * 96 + head)[:, None] * 128 + dim[None, :]
    x = tl.load(qkv + offset).to(tl.float32)
    mean_square = tl.sum(x * x, axis=1) * (1.0 / 128)
    # MUSA Triton rsqrt(+inf) yields NaN. Match eager when the FP32 sum overflows.
    inv_rms = tl.where(mean_square == float("inf"), 0.0, tl.rsqrt(mean_square + eps))
    wq = tl.load(q_weight + dim).to(tl.float32)
    wk = tl.load(k_weight + dim).to(tl.float32)
    weight = tl.where(head[:, None] < 32, wq[None, :], wk[None, :])

    # Match both BF16 rounding points in _RmsNorm before the FP32 rotation.
    normalized = (x * inv_rms[:, None]).to(tl.bfloat16).to(tl.float32)
    scaled = (normalized * weight).to(tl.bfloat16).to(tl.float32)
    even, odd = tl.split(tl.reshape(scaled, (heads_per_program, 64, 2)))
    freq = token[:, None] * 64 + tl.arange(0, 64)[None, :]
    c = tl.load(cos + freq)
    s = tl.load(sin + freq)
    rotated = tl.join(even * c - odd * s, even * s + odd * c)
    result = tl.reshape(rotated, (heads_per_program, 128))
    if local_heads == 0:
        tl.store(out + row[:, None] * 128 + dim[None, :], result)
    else:
        # Each program stays within one token and one projection (Q or K).
        # Prefix heads are replicated. Only the target tail goes to all-to-all.
        h = head % 32
        projection = head // 32
        peer = h // local_heads
        plane = (peer * 3 + projection) * local_heads + h % local_heads
        target = prefix_tokens * 96 + plane * target_tokens + (token - prefix_tokens)
        prefix = head * prefix_tokens + token
        dest = tl.where(token < prefix_tokens, prefix, target)
        tl.store(out + dest[:, None] * 128 + dim[None, :], result)
        # Q programs also copy the matching V heads without normalization or rotation.
        if (tl.program_id(0) * heads_per_program) % 64 < 32:
            v = tl.load(qkv + offset + 64 * 128)
            v_stride = tl.where(token < prefix_tokens, 32 * prefix_tokens, local_heads * target_tokens)
            v_dest = dest + 2 * v_stride
            tl.store(out + v_dest[:, None] * 128 + dim[None, :], v)


def fused_qk_norm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize and rotate Q/K from a contiguous BF16 [1, S, 3 * 4096] projection."""
    _validate_projection(qkv, q_weight, k_weight, cos, sin)
    # Larger groups change the reduction order and can change BF16 outputs.
    heads_per_program = 4
    out = torch.empty((1, qkv.shape[1], 64, 128), dtype=qkv.dtype, device=qkv.device)
    grid = (qkv.shape[1] * 64 // heads_per_program,)
    ensure_triton_cache_dir()
    with torch.musa.device(qkv.device):
        _qk_norm_rope[grid](
            qkv, q_weight, k_weight, cos, sin, out, eps, heads_per_program, 0, 0, 0, num_warps=4, enable_fp_fusion=False
        )
    return out.chunk(2, dim=2)


def fused_qk_norm_rope_pack(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    sp_size: int,
    prefix_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return replicated [3, 1, H, P, D] prefix and contiguous Ulysses send buffer."""
    _validate_projection(qkv, q_weight, k_weight, cos, sin)
    seq_len = qkv.shape[1]
    if sp_size <= 1 or 32 % sp_size or not 0 <= prefix_tokens < seq_len:
        raise ValueError("Invalid Qwen-Image SP partition or prefix length")
    local_heads = 32 // sp_size
    target_tokens = seq_len - prefix_tokens
    heads_per_program = 4
    out = torch.empty_like(qkv)
    grid = (seq_len * 64 // heads_per_program,)
    ensure_triton_cache_dir()
    with torch.musa.device(qkv.device):
        _qk_norm_rope[grid](
            qkv,
            q_weight,
            k_weight,
            cos,
            sin,
            out,
            eps,
            heads_per_program,
            local_heads,
            target_tokens,
            prefix_tokens,
            num_warps=4,
            enable_fp_fusion=False,
        )
    prefix = out[:, :prefix_tokens].view(3, 1, 32, prefix_tokens, 128)
    send = out[:, prefix_tokens:].view(sp_size, 3, 1, local_heads, target_tokens, 128)
    return prefix, send


# Shard and prefix are element counts in multiples of 128. Keep their alignment
# specialization for vector loads and stores. Only the tile count varies in alignment.
@triton.jit(do_not_specialize=["tiles"])
def _unpack_qkv_prefix(
    received: tl.tensor,
    prefix_q: tl.tensor,
    prefix_k: tl.tensor,
    prefix_v: tl.tensor,
    out: tl.tensor,
    shard: tl.tensor,
    prefix: tl.tensor,
    tiles: tl.tensor,
    peers: tl.constexpr,
    heads: tl.constexpr,
    decode: tl.constexpr,
    large: tl.constexpr,
    block: tl.constexpr,
) -> None:
    tile = tl.program_id(0)
    plane = tl.program_id(1)
    if large:
        # Cached K/V can push decode output offsets past int32 even when QKV fits.
        tile = tile.to(tl.int64)
        plane = plane.to(tl.int64)
        shard = shard.to(tl.int64)
        prefix = prefix.to(tl.int64)
    head = plane % heads
    # The Q plane excludes the cached prefix on denoising steps after prefill.
    q_prefix = tl.full((), 0, prefix.dtype) if decode else prefix
    target = peers * shard
    if plane < heads:
        start = head * (target + q_prefix)
        skip = q_prefix
    else:
        start = heads * (target + q_prefix) + (plane - heads) * (target + prefix)
        skip = prefix

    lane = tl.arange(0, block)
    if tile < peers * tiles:
        # The first dimension of received is source rank, in sequence order.
        rank = tile // tiles
        offset = (tile % tiles) * block + lane
        src = (rank * 3 * heads + plane) * shard
        dst = start + skip + rank * shard
        data = tl.load(received + src + offset, offset < shard, 0)
        tl.store(out + dst + offset, data, offset < shard)
    else:
        offset = (tile - peers * tiles) * block + lane
        if plane < heads:
            src_ptr = prefix_q
        elif plane < 2 * heads:
            src_ptr = prefix_k
        else:
            src_ptr = prefix_v
        data = tl.load(src_ptr + head * prefix + offset, offset < skip, 0)
        tl.store(out + start + offset, data, offset < skip)


def validate_packed_qkv(
    packed: torch.Tensor, prefix_q: torch.Tensor, prefix_k: torch.Tensor, prefix_v: torch.Tensor
) -> None:
    """Validate the shared send/receive layout before collective or kernel launch."""
    if packed.device.type != "musa" or packed.ndim != 6 or prefix_k.ndim != 4:
        raise ValueError("Expected 6D packed MUSA QKV and a 4D K prefix")
    peers, _, _, heads, tokens, _ = packed.shape
    if peers <= 1 or peers * heads != 32 or tokens == 0:
        raise ValueError("Invalid Qwen-Image Ulysses partition")
    _check_tensor("packed QKV", packed, (peers, 3, 1, heads, tokens, 128), packed.device)
    prefix = prefix_k.shape[2]
    if prefix_q.ndim != 4 or prefix_q.shape[2] not in (0, prefix):
        raise ValueError("Q prefix length must be zero or match the K/V prefix length")
    _check_tensor("prefix_q", prefix_q, (1, heads, prefix_q.shape[2], 128), packed.device)
    _check_tensor("prefix_k", prefix_k, (1, heads, prefix, 128), packed.device)
    _check_tensor("prefix_v", prefix_v, (1, heads, prefix, 128), packed.device)


def unpack_qkv_with_prefix(
    received: torch.Tensor,
    prefix_q: torch.Tensor,
    prefix_k: torch.Tensor,
    prefix_v: torch.Tensor,
    *,
    exchange: Callable[[torch.Tensor, torch.Tensor], object] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack received QKV, optionally exchanging the input into a matching buffer first."""
    validate_packed_qkv(received, prefix_q, prefix_k, prefix_v)
    if exchange is not None:
        # Validate before communication. The receive buffer inherits the checked layout.
        send = received
        received = torch.empty_like(send)
        exchange(received, send)
        del send
    peers, _, _, heads, tokens, dim = received.shape
    prefix = prefix_k.shape[2]
    q_prefix = prefix_q.shape[2]
    target = peers * tokens
    q_size = heads * (target + q_prefix) * dim
    kv_size = heads * (target + prefix) * dim
    out = received.new_empty((q_size + 2 * kv_size,))
    block = 1024
    tiles = triton.cdiv(tokens * dim, block)
    grid = (peers * tiles + triton.cdiv(prefix * dim, block), 3 * heads)
    ensure_triton_cache_dir()
    with torch.musa.device(received.device):
        _unpack_qkv_prefix[grid](
            received,
            prefix_q if q_prefix else prefix_k,
            prefix_k,
            prefix_v,
            out,
            tokens * dim,
            prefix * dim,
            tiles,
            peers,
            heads,
            q_prefix == 0,
            out.numel() >= 2**31,
            block,
        )
    q, k, v = out.split((q_size, kv_size, kv_size))
    return q.view(1, heads, -1, dim), k.view(1, heads, -1, dim), v.view(1, heads, -1, dim)
