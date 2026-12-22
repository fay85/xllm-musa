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

"""AutoencoderKLQwenImage21 implementation for MUSA python_v2."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python_v2.platforms.musa.models.base import lookup_state_tensor
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed

from .config import QwenImage21VaeConfig, VaeTilingConfig

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict


def validate_vae_tiling(config: VaeTilingConfig, spatial_scale: int) -> None:
    if spatial_scale <= 0:
        raise ValueError("spatial_scale must be positive")
    if min(config.tile_height, config.tile_width, config.stride_height, config.stride_width) <= 0:
        raise ValueError("VAE tile and stride dimensions must be positive")
    if config.stride_height >= config.tile_height or config.stride_width >= config.tile_width:
        raise ValueError("VAE tiles require positive vertical and horizontal overlap")
    if (
        config.tile_height % spatial_scale
        or config.tile_width % spatial_scale
        or config.stride_height % spatial_scale
        or config.stride_width % spatial_scale
    ):
        raise ValueError("VAE tile and stride dimensions must be multiples of spatial_scale")


def _blend_vae_tile(previous: torch.Tensor, current: torch.Tensor, axis: int, extent: int) -> None:
    if axis not in (3, 4):
        raise ValueError(f"Unsupported VAE blend axis: {axis}")
    extent = min(extent, previous.shape[axis], current.shape[axis])
    if extent == 0:
        return
    shape = [1, 1, 1, 1, 1]
    shape[axis] = extent
    ramp = (torch.arange(extent, device=current.device, dtype=torch.float32) / float(extent)).reshape(shape)
    from_previous = (1.0 - ramp).to(current.dtype)
    from_current = ramp.to(current.dtype)
    tail = previous.narrow(axis, previous.shape[axis] - extent, extent)
    head = current.narrow(axis, 0, extent)
    head.copy_(tail * from_previous + head * from_current)


def tiled_vae_transform(
    input_tensor: torch.Tensor,
    config: VaeTilingConfig,
    input_scale: int,
    output_scale: int,
    transform: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    if input_tensor.ndim != 5 or input_tensor.shape[0] != 1 or input_tensor.shape[2] != 1:
        raise ValueError("tiled_vae_transform expects [1, C, 1, H, W]")
    if input_scale <= 0 or output_scale <= 0 or (input_scale != 1 and output_scale != 1):
        raise ValueError("tiled_vae_transform expects one of input_scale/output_scale to be 1")
    spatial_scale = max(input_scale, output_scale)
    validate_vae_tiling(config, spatial_scale)
    in_h, in_w = int(input_tensor.shape[3]), int(input_tensor.shape[4])
    if in_h <= 0 or in_w <= 0:
        raise ValueError(f"tiled_vae_transform expects positive spatial dimensions, got ({in_h}, {in_w})")
    if in_h % input_scale or in_w % input_scale:
        raise ValueError("Input spatial dimensions must align to input_scale")

    tile_h = config.tile_height // spatial_scale * input_scale
    tile_w = config.tile_width // spatial_scale * input_scale
    stride_h = config.stride_height // spatial_scale * input_scale
    stride_w = config.stride_width // spatial_scale * input_scale
    out_h = in_h // input_scale * output_scale
    out_w = in_w // input_scale * output_scale
    blend_h = (config.tile_height - config.stride_height) // spatial_scale * output_scale
    blend_w = (config.tile_width - config.stride_width) // spatial_scale * output_scale
    out_stride_h = stride_h // input_scale * output_scale
    out_stride_w = stride_w // input_scale * output_scale
    columns = (in_w - 1) // stride_w + 1
    previous_row: list[torch.Tensor | None] = [None] * columns
    output: torch.Tensor | None = None

    for y in range(0, in_h, stride_h):
        bottom = y + min(tile_h, in_h - y)
        for col, x in enumerate(range(0, in_w, stride_w)):
            right = x + min(tile_w, in_w - x)
            tile = transform(input_tensor[:, :, :, y:bottom, x:right].contiguous())
            expected_h = (bottom - y) // input_scale * output_scale
            expected_w = (right - x) // input_scale * output_scale
            if (
                tile.ndim != 5
                or tile.shape[0] != 1
                or tile.shape[2] != 1
                or tile.shape[3] != expected_h
                or tile.shape[4] != expected_w
            ):
                raise RuntimeError("Unexpected tiled VAE output shape")
            if output is None:
                output = torch.empty(
                    (1, tile.shape[1], 1, out_h, out_w),
                    dtype=tile.dtype,
                    device=tile.device,
                )
            if y != 0:
                prev_up = previous_row[col]
                assert prev_up is not None
                _blend_vae_tile(prev_up, tile, 3, blend_h)
            if col != 0:
                prev_left = previous_row[col - 1]
                assert prev_left is not None
                _blend_vae_tile(prev_left, tile, 4, blend_w)
            out_y = y // input_scale * output_scale
            out_x = x // input_scale * output_scale
            copy_h = min(out_stride_h, out_h - out_y)
            copy_w = min(out_stride_w, out_w - out_x)
            output[:, :, :, out_y : out_y + copy_h, out_x : out_x + copy_w].copy_(tile[:, :, :, :copy_h, :copy_w])
            previous_row[col] = tile

    assert output is not None
    return output


class _VaeParallelContext:
    """1D width-parallel communication helper matching C++ VaeParallelMixin."""

    def __init__(self, group_name: str, vae_size: int, vae_rank: int) -> None:
        if vae_size <= 0:
            raise ValueError("vae_size must be positive")
        if not 0 <= vae_rank < vae_size:
            raise ValueError(f"Invalid vae_rank {vae_rank} for vae_size {vae_size}")
        self.group_name = group_name
        self.vae_size = vae_size
        self.vae_rank = vae_rank
        self._active_cell_counts: tuple[int, ...] | None = None

    @property
    def enabled(self) -> bool:
        return self.vae_size > 1

    def split(self, x: torch.Tensor, alignment: int = 1) -> torch.Tensor:
        if not self.enabled:
            return x
        if alignment <= 0 or x.shape[-1] % alignment:
            raise ValueError(f"VAE width {x.shape[-1]} is not divisible by alignment {alignment}")
        cells = x.shape[-1] // alignment
        if cells < self.vae_size:
            raise ValueError("VAE width must provide at least one aligned column per rank")
        base = cells // self.vae_size
        remainder = cells % self.vae_size
        self._active_cell_counts = tuple(base + (1 if r < remainder else 0) for r in range(self.vae_size))
        start = (self.vae_rank * base + min(self.vae_rank, remainder)) * alignment
        length = self._active_cell_counts[self.vae_rank] * alignment
        return x.narrow(-1, start, length).contiguous()

    def clear_active_split(self) -> None:
        self._active_cell_counts = None

    def merge(self, local_patch: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return local_patch
        if self._active_cell_counts is None:
            raise RuntimeError("VAE parallel merge requires an active split")
        local_cells = self._active_cell_counts[self.vae_rank]
        local_w = int(local_patch.shape[-1])
        if local_w <= 0 or local_w % local_cells != 0:
            raise RuntimeError(
                f"VAE parallel local width {local_w} is not a positive multiple of rank cell count {local_cells}"
            )
        scale = local_w // local_cells
        widths = [cells * scale for cells in self._active_cell_counts]
        if all(w == widths[0] for w in widths):
            return distributed.group_all_gather(local_patch, dim=-1, group_name=self.group_name)

        prefix_numel = 1
        for dim_size in local_patch.shape[:-1]:
            prefix_numel *= int(dim_size)
        flat_sizes = [prefix_numel * w for w in widths]
        max_flat = max(flat_sizes)
        local_flat = local_patch.contiguous().reshape(-1)
        padded = torch.zeros((max_flat,), dtype=local_patch.dtype, device=local_patch.device)
        padded[: local_flat.numel()].copy_(local_flat)
        gathered = distributed.group_all_gather(padded.unsqueeze(0), dim=0, group_name=self.group_name)
        base_shape = list(local_patch.shape[:-1])
        chunks = [
            gathered[rank_idx, : flat_sizes[rank_idx]].reshape(*base_shape, width)
            for rank_idx, width in enumerate(widths)
        ]
        return torch.cat(chunks, dim=-1)

    def exchange(self, local_patch: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return local_patch
        has_left = self.vae_rank > 0
        has_right = self.vae_rank < self.vae_size - 1
        left_col = local_patch.narrow(-1, 0, 1).contiguous()
        right_col = local_patch.narrow(-1, local_patch.shape[-1] - 1, 1).contiguous()
        left_recv = torch.empty_like(right_col) if has_left else None
        right_recv = torch.empty_like(left_col) if has_right else None

        if self.vae_rank % 2 == 0:
            if has_right:
                assert right_recv is not None
                distributed.group_send(right_col, self.vae_rank + 1, group_name=self.group_name)
                distributed.group_recv(right_recv, self.vae_rank + 1, group_name=self.group_name)
            if has_left:
                assert left_recv is not None
                distributed.group_send(left_col, self.vae_rank - 1, group_name=self.group_name)
                distributed.group_recv(left_recv, self.vae_rank - 1, group_name=self.group_name)
        else:
            if has_left:
                assert left_recv is not None
                distributed.group_recv(left_recv, self.vae_rank - 1, group_name=self.group_name)
                distributed.group_send(left_col, self.vae_rank - 1, group_name=self.group_name)
            if has_right:
                assert right_recv is not None
                distributed.group_recv(right_recv, self.vae_rank + 1, group_name=self.group_name)
                distributed.group_send(right_col, self.vae_rank + 1, group_name=self.group_name)

        left_pad = left_recv if left_recv is not None else torch.zeros_like(left_col)
        right_pad = right_recv if right_recv is not None else torch.zeros_like(right_col)
        return torch.cat((left_pad, local_patch, right_pad), dim=-1)


class _VaeConv2d(nn.Module):
    """Static-image Conv2d with optional 1D width-parallel halo exchange."""

    def __init__(
        self,
        parallel: _VaeParallelContext,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self._parallel = parallel
        self._stride = stride
        self._padding = padding
        self.weight = nn.Parameter(
            torch.empty((out_channels, in_channels, kernel_size, kernel_size), dtype=dtype, device=device)
        )
        self.bias = nn.Parameter(torch.empty((out_channels,), dtype=dtype, device=device))

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        is_5d = input_tensor.ndim == 5
        if is_5d:
            if input_tensor.shape[2] != 1:
                raise ValueError("QwenImage21 convolutions support static images (T=1) only")
            x = input_tensor.squeeze(2)
        elif input_tensor.ndim == 4:
            x = input_tensor
        else:
            raise ValueError(f"Expected 4D or 5D tensor, got {input_tensor.ndim}D")

        if self._parallel.enabled and self._stride == 1 and self._padding == 1:
            if self.weight.shape[2] != 3 or self.weight.shape[3] != 3:
                raise ValueError("Halo exchange only supports 3x3 stride-1 padding-1 convolutions")
            x = self._parallel.exchange(x)
            x = F.pad(x, (0, 0, 1, 1))
            result = F.conv2d(x, self.weight, self.bias, stride=1, padding=0)
        else:
            result = F.conv2d(x, self.weight, self.bias, stride=self._stride, padding=self._padding)
        return result.unsqueeze(2) if is_5d else result


class _ChannelNorm(nn.Module):
    """Channel-wise L2 normalization matching diffusers RMS_norm in Wan/QwenImage21 VAE."""

    def __init__(self, dim: int, *, images: bool, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self._scale = math.sqrt(float(dim))
        shape = (dim, 1, 1) if images else (dim, 1, 1, 1)
        self.gamma = nn.Parameter(torch.empty(shape, dtype=dtype, device=device))

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        x = input_tensor.to(torch.float32)
        denominator = x.square().sum(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
        return (x / denominator).to(input_tensor.dtype) * self._scale * self.gamma


class _VaeResidual(nn.Module):
    def __init__(
        self,
        parallel: _VaeParallelContext,
        in_channels: int,
        out_channels: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.norm1 = _ChannelNorm(in_channels, images=False, dtype=dtype, device=device)
        self.conv1 = _VaeConv2d(parallel, in_channels, out_channels, 3, 1, 1, dtype, device)
        self.norm2 = _ChannelNorm(out_channels, images=False, dtype=dtype, device=device)
        self.conv2 = _VaeConv2d(parallel, out_channels, out_channels, 3, 1, 1, dtype, device)
        self.conv_shortcut: _VaeConv2d | None = None
        if in_channels != out_channels:
            self.conv_shortcut = _VaeConv2d(parallel, in_channels, out_channels, 1, 1, 0, dtype, device)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        residual = self.conv_shortcut(input_tensor) if self.conv_shortcut is not None else input_tensor
        hidden = self.conv1(F.silu(self.norm1(input_tensor)))
        return self.conv2(F.silu(self.norm2(hidden))) + residual


class _VaeAttention(nn.Module):
    def __init__(
        self,
        parallel: _VaeParallelContext,
        dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self._parallel = parallel
        self.norm = _ChannelNorm(dim, images=True, dtype=dtype, device=device)
        self.to_qkv = _VaeConv2d(parallel, dim, dim * 3, 1, 1, 0, dtype, device)
        self.proj = _VaeConv2d(parallel, dim, dim, 1, 1, 0, dtype, device)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        if input_tensor.shape[2] != 1:
            raise ValueError("VAE attention supports static images (T=1) only")
        x = input_tensor.squeeze(2)
        qkv = self.to_qkv(self.norm(x))
        dim = x.shape[1]
        q_spatial = qkv.narrow(1, 0, dim)
        kv_spatial = qkv.narrow(1, dim, 2 * dim)
        key, value = self._parallel.merge(kv_spatial).chunk(2, dim=1)
        # Permute before contiguous() and reshape so H*W == 1 preserves canonical (D, D, D, 1) stride for FlashSDPA.
        query = q_spatial.permute(0, 2, 3, 1).contiguous().reshape(x.shape[0], 1, -1, x.shape[1])
        key = key.permute(0, 2, 3, 1).contiguous().reshape(x.shape[0], 1, -1, x.shape[1])
        value = value.permute(0, 2, 3, 1).contiguous().reshape(x.shape[0], 1, -1, x.shape[1])
        hidden = F.scaled_dot_product_attention(query, key, value, is_causal=False)
        hidden = hidden.squeeze(1).transpose(1, 2).reshape(x.shape)
        return self.proj(hidden).unsqueeze(2) + input_tensor


class _VaeMidBlock(nn.Module):
    def __init__(
        self,
        parallel: _VaeParallelContext,
        dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                _VaeResidual(parallel, dim, dim, dtype, device),
                _VaeResidual(parallel, dim, dim, dtype, device),
            ]
        )
        self.attentions = nn.ModuleList([_VaeAttention(parallel, dim, dtype, device)])

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](input_tensor)
        x = self.attentions[0](x)
        return self.resnets[1](x)


def _average_downsample(
    input_tensor: torch.Tensor,
    output_channels: int,
    factor_t: int,
    factor_s: int,
) -> torch.Tensor:
    if input_tensor.ndim != 5:
        raise ValueError("_average_downsample expects 5D tensor")
    if input_tensor.shape[3] % factor_s or input_tensor.shape[4] % factor_s:
        raise ValueError("Spatial dimensions must be divisible by factor_s")
    factor = factor_t * factor_s * factor_s
    if (input_tensor.shape[1] * factor) % output_channels:
        raise ValueError("Channel count * factor must be divisible by output_channels")
    group = (input_tensor.shape[1] * factor) // output_channels
    pad_t = (factor_t - input_tensor.shape[2] % factor_t) % factor_t
    x = F.pad(input_tensor, (0, 0, 0, 0, pad_t, 0)) if pad_t > 0 else input_tensor
    batch, channels, frames_total, height_total, width_total = x.shape
    frames = frames_total // factor_t
    height = height_total // factor_s
    width = width_total // factor_s
    x = (
        x.reshape(batch, channels, frames, factor_t, height, factor_s, width, factor_s)
        .permute(0, 1, 3, 5, 7, 2, 4, 6)
        .contiguous()
    )
    return x.reshape(batch, output_channels, group, frames, height, width).mean(dim=2)


def _duplicate_upsample(
    input_tensor: torch.Tensor,
    output_channels: int,
    factor_t: int,
    factor_s: int,
) -> torch.Tensor:
    if input_tensor.ndim != 5 or input_tensor.shape[2] != 1:
        raise ValueError("_duplicate_upsample supports static images (T=1) only")
    factor = factor_t * factor_s * factor_s
    if (output_channels * factor) % input_tensor.shape[1]:
        raise ValueError("output_channels * factor must be divisible by input channels")
    repeats = (output_channels * factor) // input_tensor.shape[1]
    batch, _, frames, height, width = input_tensor.shape
    x = (
        input_tensor.repeat_interleave(repeats, dim=1)
        .reshape(batch, output_channels, factor_t, factor_s, factor_s, frames, height, width)
        .permute(0, 1, 5, 2, 6, 3, 7, 4)
        .contiguous()
        .reshape(batch, output_channels, frames * factor_t, height * factor_s, width * factor_s)
    )
    return x[:, :, factor_t - 1 :, :, :]


class _VaeResample(nn.Module):
    def __init__(
        self,
        parallel: _VaeParallelContext,
        dim: int,
        *,
        up: bool,
        temporal: bool,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self._parallel = parallel
        self._up = up
        self.resample = nn.Sequential(
            nn.Identity(),
            _VaeConv2d(parallel, dim, dim, 3, 1 if up else 2, 1 if up else 0, dtype, device),
        )
        self.time_conv: _VaeConv2d | None = None
        if temporal:
            self.time_conv = _VaeConv2d(parallel, dim, 2 * dim if up else dim, 1, 1, 0, dtype, device)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        if input_tensor.shape[2] != 1:
            raise ValueError("VaeResample supports static images (T=1) only")
        x = input_tensor.squeeze(2)
        if self._up:
            x = x.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
        elif self._parallel.enabled:
            if x.shape[-1] % 2:
                raise ValueError("VAE width shards must preserve downsample stride alignment")
            x = self._parallel.exchange(x)[..., 1:]
            x = F.pad(x, (0, 0, 0, 1))
        else:
            x = F.pad(x, (0, 1, 0, 1))
        return self.resample[1](x).unsqueeze(2)


class _VaeDownBlock(nn.Module):
    def __init__(
        self,
        parallel: _VaeParallelContext,
        in_channels: int,
        out_channels: int,
        num_res_blocks: int,
        *,
        down: bool,
        temporal: bool,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self._out_channels = out_channels
        self._factor_t = 2 if temporal else 1
        self._factor_s = 2 if down else 1
        self.resnets = nn.ModuleList(
            [
                _VaeResidual(parallel, in_channels if i == 0 else out_channels, out_channels, dtype, device)
                for i in range(num_res_blocks)
            ]
        )
        self.downsampler: _VaeResample | None = None
        if down:
            self.downsampler = _VaeResample(
                parallel, out_channels, up=False, temporal=temporal, dtype=dtype, device=device
            )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        x = input_tensor
        for block in self.resnets:
            x = block(x)
        if self.downsampler is not None:
            x = self.downsampler(x)
        return x + _average_downsample(input_tensor, self._out_channels, self._factor_t, self._factor_s)


class _VaeUpBlock(nn.Module):
    def __init__(
        self,
        parallel: _VaeParallelContext,
        in_channels: int,
        out_channels: int,
        num_res_blocks: int,
        *,
        up: bool,
        temporal: bool,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self._out_channels = out_channels
        self._factor_t = 2 if temporal else 1
        self.resnets = nn.ModuleList(
            [
                _VaeResidual(parallel, in_channels if i == 0 else out_channels, out_channels, dtype, device)
                for i in range(num_res_blocks + 1)
            ]
        )
        self.upsampler: _VaeResample | None = None
        if up:
            self.upsampler = _VaeResample(
                parallel, out_channels, up=True, temporal=temporal, dtype=dtype, device=device
            )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        x = input_tensor
        for block in self.resnets:
            x = block(x)
        if self.upsampler is not None:
            x = self.upsampler(x) + _duplicate_upsample(input_tensor, self._out_channels, self._factor_t, 2)
        return x


class _VaeEncoder(nn.Module):
    def __init__(
        self,
        parallel: _VaeParallelContext,
        config: QwenImage21VaeConfig,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.conv_in = _VaeConv2d(parallel, config.in_channels, config.base_dim, 3, 1, 1, dtype, device)
        down_blocks: list[nn.Module] = []
        in_ch = config.base_dim
        num_stages = len(config.dim_mult)
        for i, mult in enumerate(config.dim_mult):
            out_ch = config.base_dim * mult
            down = i + 1 < num_stages
            temporal = down and config.temperal_downsample[i]
            down_blocks.append(
                _VaeDownBlock(
                    parallel,
                    in_ch,
                    out_ch,
                    config.num_res_blocks,
                    down=down,
                    temporal=temporal,
                    dtype=dtype,
                    device=device,
                )
            )
            in_ch = out_ch
        self.down_blocks = nn.ModuleList(down_blocks)
        self.mid_block = _VaeMidBlock(parallel, in_ch, dtype, device)
        self.norm_out = _ChannelNorm(in_ch, images=False, dtype=dtype, device=device)
        self.conv_out = _VaeConv2d(parallel, in_ch, 2 * config.z_dim, 3, 1, 1, dtype, device)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(input_tensor)
        for block in self.down_blocks:
            x = block(x)
        return self.conv_out(F.silu(self.norm_out(self.mid_block(x))))


class _VaeDecoder(nn.Module):
    def __init__(
        self,
        parallel: _VaeParallelContext,
        config: QwenImage21VaeConfig,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        rev_mult = list(reversed(config.dim_mult))
        rev_temporal = list(reversed(config.temperal_downsample))
        in_ch = config.decoder_base_dim * rev_mult[0]
        self.conv_in = _VaeConv2d(parallel, config.z_dim, in_ch, 3, 1, 1, dtype, device)
        self.mid_block = _VaeMidBlock(parallel, in_ch, dtype, device)
        up_blocks: list[nn.Module] = []
        num_stages = len(rev_mult)
        for i, mult in enumerate(rev_mult):
            out_ch = config.decoder_base_dim * mult
            up = i + 1 < num_stages
            temporal = up and rev_temporal[i]
            up_blocks.append(
                _VaeUpBlock(
                    parallel,
                    in_ch,
                    out_ch,
                    config.num_res_blocks,
                    up=up,
                    temporal=temporal,
                    dtype=dtype,
                    device=device,
                )
            )
            in_ch = out_ch
        self.up_blocks = nn.ModuleList(up_blocks)
        self.norm_out = _ChannelNorm(in_ch, images=False, dtype=dtype, device=device)
        self.conv_out = _VaeConv2d(parallel, in_ch, config.out_channels, 3, 1, 1, dtype, device)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        x = self.mid_block(self.conv_in(input_tensor))
        for block in self.up_blocks:
            x = block(x)
        return self.conv_out(F.silu(self.norm_out(x)))


def prepare_vae_latent_stats(config: QwenImage21VaeConfig, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert and validate VAE latent statistics in the target dtype on CPU before device upload."""
    mean_cpu = torch.tensor(config.latents_mean, dtype=torch.float64).to(dtype=dtype)
    std_cpu = torch.tensor(config.latents_std, dtype=torch.float64).to(dtype=dtype)
    if not bool(torch.isfinite(mean_cpu).all().item()):
        raise ValueError(f"latents_mean entries must remain finite in {dtype}")
    if not bool((torch.isfinite(std_cpu) & (std_cpu > 0)).all().item()):
        raise ValueError(f"latents_std entries must remain positive and finite in {dtype}")
    return mean_cpu, std_cpu


class AutoencoderKLQwenImage21(nn.Module):
    """Qwen-Image-2.1 4-channel RGBA VAE with 1D width parallelism and tiling."""

    def __init__(
        self,
        config: QwenImage21VaeConfig,
        *,
        dtype: torch.dtype,
        device: torch.device,
        vae_group_name: str = "dit_vae",
        vae_size: int = 1,
        vae_rank: int = 0,
    ) -> None:
        super().__init__()
        config.validate()
        mean_cpu, std_cpu = prepare_vae_latent_stats(config, dtype)
        spatial_scale = 1 << len(config.temperal_downsample)

        self.config = config
        self.dtype = dtype
        self.device = device
        self.spatial_scale = spatial_scale
        self._parallel = _VaeParallelContext(vae_group_name, vae_size, vae_rank)
        self._tiling_enabled = False
        self._tiling_config = VaeTilingConfig()

        self.encoder = _VaeEncoder(self._parallel, config, dtype, device)
        self.quant_conv = _VaeConv2d(self._parallel, 2 * config.z_dim, 2 * config.z_dim, 1, 1, 0, dtype, device)
        self.post_quant_conv = _VaeConv2d(self._parallel, config.z_dim, config.z_dim, 1, 1, 0, dtype, device)
        self.decoder = _VaeDecoder(self._parallel, config, dtype, device)

        self.register_buffer(
            "_latents_mean", mean_cpu.to(device=device).reshape(1, config.z_dim, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "_latents_std", std_cpu.to(device=device).reshape(1, config.z_dim, 1, 1, 1), persistent=False
        )

    def enable_tiling(self, config: VaeTilingConfig | None = None) -> None:
        if self._parallel.enabled:
            raise ValueError("VAE width parallelism and approximate tiling cannot be combined")
        cfg = config if config is not None else VaeTilingConfig()
        validate_vae_tiling(cfg, self.spatial_scale)
        self._tiling_config = cfg
        self._tiling_enabled = True

    def disable_tiling(self) -> None:
        self._tiling_enabled = False

    @property
    def tiling_enabled(self) -> bool:
        return self._tiling_enabled

    @property
    def tiling_config(self) -> VaeTilingConfig:
        return self._tiling_config

    def _check_input(self, input_tensor: torch.Tensor, channels: int) -> None:
        if (
            input_tensor.ndim != 5
            or input_tensor.shape[0] != 1
            or input_tensor.shape[1] != channels
            or input_tensor.shape[2] != 1
            or input_tensor.shape[3] <= 0
            or input_tensor.shape[4] <= 0
        ):
            raise ValueError(f"Expected [1, {channels}, 1, H, W], got {tuple(input_tensor.shape)}")

    def _encode_moments_untiled(self, image: torch.Tensor) -> torch.Tensor:
        return self.quant_conv(self.encoder(image))

    def _decode_untiled(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.post_quant_conv(latent))

    def encode_moments(self, image: torch.Tensor) -> torch.Tensor:
        self._check_input(image, self.config.in_channels)
        if image.shape[3] % self.spatial_scale or image.shape[4] % self.spatial_scale:
            raise ValueError("VAE encode spatial dimensions must be multiples of spatial_scale")
        if self._tiling_enabled and (
            image.shape[3] > self._tiling_config.tile_height or image.shape[4] > self._tiling_config.tile_width
        ):
            return tiled_vae_transform(
                image,
                self._tiling_config,
                self.spatial_scale,
                1,
                self._encode_moments_untiled,
            )
        local = self._parallel.split(image, alignment=self.spatial_scale)
        try:
            return self._parallel.merge(self._encode_moments_untiled(local))
        finally:
            self._parallel.clear_active_split()

    def encode_mode(self, image: torch.Tensor) -> torch.Tensor:
        return self.encode_moments(image).chunk(2, dim=1)[0]

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        self._check_input(latent, self.config.z_dim)
        if self._tiling_enabled and (
            latent.shape[3] > self._tiling_config.tile_height // self.spatial_scale
            or latent.shape[4] > self._tiling_config.tile_width // self.spatial_scale
        ):
            return tiled_vae_transform(
                latent,
                self._tiling_config,
                1,
                self.spatial_scale,
                self._decode_untiled,
            )
        local = self._parallel.split(latent, alignment=1)
        try:
            return self._parallel.merge(self._decode_untiled(local))
        finally:
            self._parallel.clear_active_split()

    def normalize_latents(self, latent: torch.Tensor) -> torch.Tensor:
        self._check_input(latent, self.config.z_dim)
        mean = self._latents_mean.to(device=latent.device, dtype=latent.dtype)
        std = self._latents_std.to(device=latent.device, dtype=latent.dtype)
        return (latent - mean) / std

    def denormalize_latents(self, latent: torch.Tensor) -> torch.Tensor:
        self._check_input(latent, self.config.z_dim)
        mean = self._latents_mean.to(device=latent.device, dtype=latent.dtype)
        std = self._latents_std.to(device=latent.device, dtype=latent.dtype)
        return latent * std + mean

    @torch.no_grad()
    def load_weights(self, state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict]) -> None:
        for name, param in self.named_parameters():
            value = lookup_state_tensor(state_dicts, name)
            if value is None:
                raise KeyError(f"VAE checkpoint is missing tensor {name!r}")
            if tuple(value.shape) != tuple(param.shape):
                raise ValueError(f"VAE tensor {name!r} has shape {tuple(value.shape)}, expected {tuple(param.shape)}")
            param.copy_(value.to(dtype=param.dtype))
