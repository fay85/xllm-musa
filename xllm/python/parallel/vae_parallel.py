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

"""Spatial parallelism for the Wan / XVAE decoder.

Default is 2D: factor the VAE group into a near-square ``H x W`` grid
(16 ranks → 4x4) and give each rank a contiguous tile. Flip
``VAE_HW_SPLIT`` to ``False`` for the previous 1D W-only split. Conv
layers obtain neighbour rows/columns through
:meth:`VaeParallelMixin.exchange`; ops needing the full tensor use
:meth:`VaeParallelMixin.merge` then :meth:`VaeParallelMixin.split`.
When the group is absent or has a single rank, every operation is an
identity.
"""

from __future__ import annotations

import torch

from scripts.logger import logger
from xllm.python.distributed import collectives

# True: near-square H×W tiles (16 ranks → 4×4). False: previous W-only 1D split.
VAE_HW_SPLIT = True

_LOGGED_GRID = False


def vae_hw_grid(world: int) -> tuple[int, int]:
    """Factor ``world`` into a near-square ``(grid_h, grid_w)``."""
    if world <= 0:
        raise ValueError(f"VAE world must be positive, got {world}")
    grid_h = int(world**0.5)
    while world % grid_h:
        grid_h -= 1
    return grid_h, world // grid_h


def vae_extent(length: int, rank: int, world: int) -> tuple[int, int]:
    """``(start, local)`` slice of ``length`` for ``rank`` in ``world`` parts."""
    base = length // world
    remainder = length % world
    start = rank * base + min(rank, remainder)
    local = base + (1 if rank < remainder else 0)
    return start, local


class VaeParallelMixin:
    """Mixin providing 1D (W) or 2D (H×W) spatial-parallel VAE encode/decode.

    ``vae_group`` is the registered group name (e.g. ``"dit_vae"``); ``None``
    or an unregistered name makes every operation an identity.
    """

    def __init__(self, vae_group: str | None = None) -> None:
        self.vae_group = vae_group

    # ---- queries -----------------------------------------------------------

    def vae_parallel_enabled(self, device: torch.device | None = None) -> bool:
        return self._size(self._resolve_device(device)) > 1

    # ---- operations (identity when parallelism is disabled) -----------------

    def split(self, x: torch.Tensor) -> torch.Tensor:
        """Split the global tensor into this rank's spatial tile."""
        if not self.vae_parallel_enabled(x.device):
            return x
        height, width = x.size(-2), x.size(-1)
        h_rank, w_rank, grid_h, grid_w = self._coords(x.device)
        h_start, local_h = vae_extent(height, h_rank, grid_h)
        w_start, local_w = vae_extent(width, w_rank, grid_w)
        self._log_grid_once(x.device, height, width, local_h, local_w)
        tile = x.narrow(-1, w_start, local_w)
        if grid_h > 1:
            tile = tile.narrow(-2, h_start, local_h)
        return tile.contiguous()

    def merge(self, local_patch: torch.Tensor) -> torch.Tensor:
        """All-gather local tiles and reconstruct the global spatial tensor."""
        if not self.vae_parallel_enabled(local_patch.device):
            return local_patch

        size = self._size(local_patch.device)
        rank = self._rank(local_patch.device)
        _, _, grid_h, grid_w = self._coords(local_patch.device)
        prefix_numel = 1
        for dim in range(local_patch.dim() - 2):
            prefix_numel *= local_patch.size(dim)

        meta = torch.tensor(
            [[local_patch.size(-2), local_patch.size(-1)]],
            dtype=torch.int64,
            device=local_patch.device,
        )
        gathered_meta = collectives.all_gather(meta, 0, size, self.vae_group)
        meta_host = gathered_meta.tolist()
        heights = [int(row[0]) for row in meta_host]
        widths = [int(row[1]) for row in meta_host]
        flat_sizes = [prefix_numel * heights[i] * widths[i] for i in range(size)]

        gathered = collectives.all_gather_variable(
            local_patch.reshape(-1).contiguous(),
            flat_sizes,
            rank,
            self.vae_group,
        )

        orig = list(local_patch.shape)
        tiles: list[torch.Tensor] = []
        offset = 0
        for height, width, flat_size in zip(heights, widths, flat_sizes):
            shape = orig.copy()
            shape[-2] = height
            shape[-1] = width
            tiles.append(gathered[offset : offset + flat_size].reshape(shape))
            offset += flat_size
        if grid_h == 1:
            return torch.cat(tiles, dim=-1)
        rows = []
        for row in range(grid_h):
            cols = tiles[row * grid_w : (row + 1) * grid_w]
            rows.append(torch.cat(cols, dim=-1))
        return torch.cat(rows, dim=-2)

    def exchange(self, local_patch: torch.Tensor, pad: bool, *, halo: int = 1) -> torch.Tensor:
        """Halo exchange. 1D exchanges W; 2D exchanges W then H (corners ride H).

        If ``pad`` is true, missing neighbours are zero-padded; otherwise the
        received halo is concatenated without padding (upsample trim path).
        Even/odd send/recv ordering avoids deadlock in the blocking ring.
        """
        if not self.vae_parallel_enabled(local_patch.device):
            return local_patch
        x = self._exchange_axis(local_patch, pad, axis="w", halo=halo)
        _, _, grid_h, _ = self._coords(local_patch.device)
        if grid_h > 1:
            x = self._exchange_axis(x, pad, axis="h", halo=halo)
        return x

    def trim_halo(self, x: torch.Tensor, per_side: int) -> torch.Tensor:
        """Trim halo after an upsample. 1D trims W; 2D trims W then H."""
        if not self.vae_parallel_enabled(x.device):
            return x
        x = self._trim_axis(x, per_side, axis="w")
        _, _, grid_h, _ = self._coords(x.device)
        if grid_h > 1:
            x = self._trim_axis(x, per_side, axis="h")
        return x

    def crop_conv_halo(self, x: torch.Tensor) -> torch.Tensor:
        """Drop the 1-pixel conv halo that ``exchange(pad=True)`` added."""
        if not self.vae_parallel_enabled(x.device):
            return x
        _, _, grid_h, _ = self._coords(x.device)
        x = x[..., 1 : x.size(-1) - 1]
        if grid_h > 1:
            x = x[..., 1 : x.size(-2) - 1, :]
        return x

    # ---- internals ----------------------------------------------------------

    def _resolve_device(self, device: torch.device | None) -> torch.device:
        if device is not None:
            return device
        device_attr = getattr(self, "device", None)
        if isinstance(device_attr, torch.device):
            return device_attr
        raise RuntimeError(
            "VaeParallelMixin requires a `device` attribute (torch.device) to "
            "resolve its process group when no tensor is available"
        )

    def _size(self, device: torch.device) -> int:
        return collectives.named_group_size(self.vae_group, device)

    def _rank(self, device: torch.device) -> int:
        return collectives.named_group_rank(self.vae_group, device)

    def _coords(self, device: torch.device) -> tuple[int, int, int, int]:
        size = self._size(device)
        rank = self._rank(device)
        if not VAE_HW_SPLIT:
            return 0, rank, 1, size
        grid_h, grid_w = vae_hw_grid(size)
        return rank // grid_w, rank % grid_w, grid_h, grid_w

    def _log_grid_once(
        self,
        device: torch.device,
        height: int,
        width: int,
        local_h: int,
        local_w: int,
    ) -> None:
        global _LOGGED_GRID
        if _LOGGED_GRID or self._rank(device) != 0:
            return
        h_rank, w_rank, grid_h, grid_w = self._coords(device)
        mode = "hw" if grid_h > 1 else "w"
        logger.info(
            "[vae-parallel] split=%s grid=%sx%s world=%s global=(%s,%s) local=(%s,%s) "
            "rank0_tile=(%s,%s) VAE_HW_SPLIT=%s",
            mode,
            grid_h,
            grid_w,
            self._size(device),
            height,
            width,
            local_h,
            local_w,
            h_rank,
            w_rank,
            VAE_HW_SPLIT,
        )
        _LOGGED_GRID = True

    def _neighbors(self, device: torch.device, axis: str) -> tuple[bool, bool, int, int]:
        rank = self._rank(device)
        h_rank, w_rank, grid_h, grid_w = self._coords(device)
        if axis == "w":
            has_lo, has_hi = w_rank > 0, w_rank < grid_w - 1
            return has_lo, has_hi, rank - 1, rank + 1
        has_lo, has_hi = h_rank > 0, h_rank < grid_h - 1
        return has_lo, has_hi, rank - grid_w, rank + grid_w

    def _exchange_axis(self, local_patch: torch.Tensor, pad: bool, axis: str, halo: int) -> torch.Tensor:
        dim = -1 if axis == "w" else -2
        length = local_patch.size(dim)
        lo_halo = local_patch.narrow(dim, 0, halo).contiguous()
        hi_halo = local_patch.narrow(dim, length - halo, halo).contiguous()
        device = local_patch.device
        has_lo, has_hi, lo_rank, hi_rank = self._neighbors(device, axis)
        h_rank, w_rank, _, _ = self._coords(device)
        even = (w_rank if axis == "w" else h_rank) % 2 == 0

        lo_recv = torch.empty_like(lo_halo) if has_lo else None
        hi_recv = torch.empty_like(hi_halo) if has_hi else None
        group = self.vae_group
        if even:
            if has_hi:
                collectives.send(hi_halo, hi_rank, group)
                hi_recv = collectives.recv(hi_halo, hi_rank, group)
            if has_lo:
                collectives.send(lo_halo, lo_rank, group)
                lo_recv = collectives.recv(lo_halo, lo_rank, group)
        else:
            if has_lo:
                lo_recv = collectives.recv(lo_halo, lo_rank, group)
                collectives.send(lo_halo, lo_rank, group)
            if has_hi:
                hi_recv = collectives.recv(hi_halo, hi_rank, group)
                collectives.send(hi_halo, hi_rank, group)

        if pad:
            lo_pad = lo_recv if has_lo else torch.zeros_like(lo_halo)
            hi_pad = hi_recv if has_hi else torch.zeros_like(hi_halo)
            return torch.cat([lo_pad, local_patch, hi_pad], dim=dim)
        if not has_lo:
            return torch.cat([local_patch, hi_recv], dim=dim)
        if not has_hi:
            return torch.cat([lo_recv, local_patch], dim=dim)
        return torch.cat([lo_recv, local_patch, hi_recv], dim=dim)

    def _trim_axis(self, x: torch.Tensor, per_side: int, axis: str) -> torch.Tensor:
        dim = -1 if axis == "w" else -2
        has_lo, has_hi, _, _ = self._neighbors(x.device, axis)
        length = x.size(dim)
        if has_lo and has_hi:
            return x.narrow(dim, per_side, length - 2 * per_side)
        if not has_lo:
            return x.narrow(dim, 0, length - per_side)
        return x.narrow(dim, per_side, length - per_side)
