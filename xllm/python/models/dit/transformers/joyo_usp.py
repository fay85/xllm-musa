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

"""Generic Ulysses + ring USP helpers.

Public modes are ``ulysses`` and ``ulysses{U}ring{R}``. Bare ``ulysses``
takes its width from ``sp_size``. ``ulysses{U}ring1`` is the same Ulysses
layout with an explicit width ``U``. Ring width ``R >= 2`` keeps Ulysses
inside a contiguous group of ``U`` ranks; the ring pairs the same local
rank across those groups. Attention, padded KV gather, LSE merge and
cross-host prompt sync all take that topology instead of a model-global
ring size.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from xllm.python import kernels
from xllm.python.distributed import collectives

try:
    from scripts.logger import logger
except ImportError:
    logger = logging.getLogger(__name__)

USP_U_GROUP = "dit_usp_u"
USP_R_GROUP = "dit_usp_r"
# One Ascend host currently exposes 16 devices. Cross-host USP starts when
# the SP world is wider than that host.
HOST_DEVICE_COUNT = 16
# Host-B HCCL AICPU (RunAicpuRpcSrvLaunchV2_*) dies with RankID:-1 on short
# NPU all-gathers whose communicator is a remote ring. USP KV pads locally so
# that path is not used; collectives.all_gather stays unpadded.
HCCL_AICPU_MIN_ROWS = 8192
# Public names are ulysses or ulysses{U}ring{R}, for example
# ulysses16ring2, ulysses16ring3, or ulysses8ring2. Ring size 1 is Ulysses.
_NAMED_SP_MODE = re.compile(r"^ulysses([1-9]\d*)ring([1-9]\d*)$")
_RING_STREAMS = threading.local()
_CROSS_HOST_TE_TICK = 0
_LINKED_RINGS: set[tuple[str, str]] = set()
_MERGE_OP = None
_MERGE_OP_MISSING = False
_ACL_DTYPES = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 27}
_LSE_FLOOR = -3.0e38
_LSE_SUM_FLOOR = 1.0e-30
# RingAttentionMerge tiling: cols is a multiple of 64 and at most 512, blocks at most 16.
_MERGE_MIN_COLS = 64
_MERGE_MAX_COLS = 512
_MERGE_MAX_BLOCKS = 16


@dataclass(frozen=True)
class UspTopology:
    """Ulysses width, ring width, and the public mode that selected them."""

    mode: str
    u_size: int
    r_size: int

    @property
    def sp_size(self) -> int:
        return self.u_size * self.r_size

    @property
    def cross_host(self) -> bool:
        return self.sp_size > HOST_DEVICE_COUNT


def parse_named_sp_mode(sp_mode: str) -> UspTopology | None:
    """Return the topology for ``ulysses{U}ring{R}``, including R = 1."""
    matched = _NAMED_SP_MODE.fullmatch(sp_mode)
    if matched is None:
        return None
    return UspTopology(sp_mode, int(matched.group(1)), int(matched.group(2)))


def parse_usp_mode(sp_mode: str) -> UspTopology | None:
    """Return the USP topology for ``ulysses{U}ring{R}`` with R >= 2."""
    topology = parse_named_sp_mode(sp_mode)
    if topology is None or topology.r_size < 2:
        return None
    return topology


def is_ulysses_mode(sp_mode: str) -> bool:
    """Bare ulysses, or ulysses{U}ring1 with an explicit Ulysses width."""
    if sp_mode == "ulysses":
        return True
    topology = parse_named_sp_mode(sp_mode)
    return topology is not None and topology.r_size == 1


def is_usp_mode(sp_mode: str) -> bool:
    """Ulysses-U plus ring-R attention."""
    return parse_usp_mode(sp_mode) is not None


def is_cross_host_usp(sp_mode: str) -> bool:
    """Multi-host USP: experts and text encode stay on the owning host."""
    topology = parse_usp_mode(sp_mode)
    return topology is not None and topology.cross_host


def usp_memberships(sp_ranks: Sequence[int], u_size: int, r_size: int) -> tuple[list[list[int]], list[list[int]]]:
    """Contiguous Ulysses groups of ``u_size`` and ring groups of ``r_size``.

    Multi-host USP keeps Ulysses inside one host and pairs the same local rank
    across hosts. Single-host USP uses the same layout at a narrower Ulysses
    width.
    """
    ranks = list(sp_ranks)
    world = u_size * r_size
    if r_size < 2:
        raise ValueError(f"USP ring size must be >= 2, got {r_size}")
    if len(ranks) != world:
        raise ValueError(f"USP U{u_size} R{r_size} requires {world} SP ranks, got {len(ranks)}")
    u_groups = [ranks[host * u_size : (host + 1) * u_size] for host in range(r_size)]
    r_groups = [[ranks[index + host * u_size] for host in range(r_size)] for index in range(u_size)]
    return u_groups, r_groups


def init_usp_process_groups(sp_group: str, device: torch.device, u_size: int, r_size: int) -> None:
    """Create Ulysses and ring process groups for USP width ``u_size`` x ``r_size``."""
    sp_ranks = collectives.named_group_ranks(sp_group, device)
    u_groups, r_groups = usp_memberships(sp_ranks, u_size, r_size)
    collectives.register_named_subgroups(USP_U_GROUP, u_groups, device)
    collectives.register_named_subgroups(USP_R_GROUP, r_groups, device)


def ring_side_stream(device: torch.device) -> torch.Stream:
    """Per-device stream that hides the USP ring KV gather behind Ulysses Q."""
    streams = getattr(_RING_STREAMS, "by_device", None)
    if streams is None:
        streams = _RING_STREAMS.by_device = {}
    if device not in streams:
        streams[device] = torch.npu.Stream(device=device)
    return streams[device]


def _needs_short_gather_pad(x: torch.Tensor, dim: int) -> bool:
    if dim < 0:
        dim += x.dim()
    return x.device.type == "npu" and int(x.shape[dim]) < HCCL_AICPU_MIN_ROWS


def _pack_short_gather(x: torch.Tensor, dim: int, min_rows: int) -> tuple[torch.Tensor, int]:
    """Pad a short ring payload so HCCL takes the AIV/RDMA path; length is int32 bits."""
    if dim < 0:
        dim += x.dim()
    x = x.contiguous()
    local = int(x.shape[dim])
    if local > min_rows:
        raise ValueError(f"padded all-gather local size {local} exceeds {min_rows}")
    elems_per_row = max(1, x.numel() // x.shape[dim])
    header_rows = 1
    if elems_per_row * x.element_size() < 4:
        header_rows = (3 + elems_per_row * x.element_size()) // max(x.element_size(), 1)
    header_shape = list(x.shape)
    header_shape[dim] = header_rows
    header = x.new_zeros(header_shape)
    header.view(torch.uint8).reshape(-1)[:4].copy_(
        torch.tensor([local], dtype=torch.int32, device=x.device).view(torch.uint8)
    )
    pieces = [header, x]
    pad = min_rows - local
    if pad:
        pad_shape = list(x.shape)
        pad_shape[dim] = pad
        pieces.append(x.new_zeros(pad_shape))
    return torch.cat(pieces, dim=dim).contiguous(), header_rows


def _unpack_short_gather(chunks: Sequence[torch.Tensor], dim: int, header_rows: int, min_rows: int) -> torch.Tensor:
    recovered: list[torch.Tensor] = []
    for chunk in chunks:
        header_view = chunk.narrow(dim, 0, header_rows).contiguous()
        length = int(header_view.view(torch.uint8).reshape(-1)[:4].cpu().contiguous().view(torch.int32)[0].item())
        if length < 0 or length > min_rows:
            raise RuntimeError(f"padded all-gather received invalid length {length}")
        recovered.append(chunk.narrow(dim, header_rows, length))
    return torch.cat(recovered, dim=dim)


def all_gather_with_fixed_pad(
    x: torch.Tensor,
    dim: int,
    world_size: int,
    group: torch.distributed.ProcessGroup,
    min_rows: int,
) -> torch.Tensor:
    """Sync ring all-gather with AICPU padding. Shared by every USP mode."""
    if dim < 0:
        dim += x.dim()
    send, header_rows = _pack_short_gather(x, dim, min_rows)
    send_rows = int(send.shape[dim])
    dist = torch.distributed
    if dim == 0:
        gathered = send.new_empty((send_rows * world_size, *send.shape[1:]))
        dist.all_gather_into_tensor(gathered, send, group=group)
        chunks = gathered.split(send_rows, dim=0)
    else:
        chunks = [torch.empty_like(send) for _ in range(world_size)]
        dist.all_gather(chunks, send, group=group)
    return _unpack_short_gather(chunks, dim, header_rows, min_rows)


def launch_all_gather_with_fixed_pad(
    x: torch.Tensor,
    dim: int,
    world_size: int,
    group: torch.distributed.ProcessGroup,
    min_rows: int,
) -> Callable[[], torch.Tensor]:
    """Async ring all-gather with AICPU padding. Shared by every USP mode."""
    if dim < 0:
        dim += x.dim()
    send, header_rows = _pack_short_gather(x, dim, min_rows)
    send_rows = int(send.shape[dim])
    dist = torch.distributed
    if dim == 0:
        gathered = send.new_empty((send_rows * world_size, *send.shape[1:]))
        work = dist.all_gather_into_tensor(gathered, send, group=group, async_op=True)

        def wait_dim0() -> torch.Tensor:
            work.wait()
            return _unpack_short_gather(gathered.split(send_rows, dim=0), dim, header_rows, min_rows)

        return wait_dim0
    chunks = [torch.empty_like(send) for _ in range(world_size)]
    work = dist.all_gather(chunks, send, group=group, async_op=True)

    def wait_dim() -> torch.Tensor:
        work.wait()
        return _unpack_short_gather(chunks, dim, header_rows, min_rows)

    return wait_dim


def _require_ring_group(device: torch.device) -> torch.distributed.ProcessGroup:
    group = collectives.named_group(USP_R_GROUP, device)
    if group is None:
        raise RuntimeError(f"{USP_R_GROUP} collective called before its process group was initialized")
    return group


def ring_all_gather_kv(packed: torch.Tensor) -> torch.Tensor:
    """All-gather post-Ulysses packed KV across the ring group."""
    r_size = collectives.named_group_size(USP_R_GROUP, packed.device)
    squeeze = packed.size(0) == 1
    local = packed.squeeze(0) if squeeze else packed
    dim = 0 if squeeze else 1
    if _needs_short_gather_pad(local, dim):
        gathered = all_gather_with_fixed_pad(
            local, dim, r_size, _require_ring_group(packed.device), HCCL_AICPU_MIN_ROWS
        )
    else:
        gathered = collectives.all_gather(local, dim, r_size, USP_R_GROUP)
    return gathered.unsqueeze(0) if squeeze else gathered


def pack_ring_kv(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Keep the transport row count for short HCCL transfers, but store K then V as dense planes."""
    batch, tokens, heads, width = k.shape
    return torch.stack((k, v), dim=1).view(batch, tokens, 2 * heads, width)


def ring_kv_views(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover K and V without copying a received block."""
    batch, tokens, channels, width = packed.shape
    k, v = packed.view(batch, 2, tokens, channels // 2, width).unbind(dim=1)
    return k, v


def launch_ring_kv_gather(packed: torch.Tensor) -> Callable[[], torch.Tensor]:
    """Queue the ring packed-KV all-gather with ``async_op`` so Q Ulysses can hide it."""
    dist = torch.distributed
    group = _require_ring_group(packed.device)
    r_size = group.size()
    squeeze = packed.size(0) == 1
    local = packed.squeeze(0).contiguous() if squeeze else packed.contiguous()
    dim = 0 if squeeze else 1
    if _needs_short_gather_pad(local, dim):
        wait_gather = launch_all_gather_with_fixed_pad(local, dim, r_size, group, HCCL_AICPU_MIN_ROWS)

        def wait_padded() -> torch.Tensor:
            gathered = wait_gather()
            return gathered.unsqueeze(0) if squeeze else gathered

        return wait_padded
    if squeeze:
        gathered = local.new_empty((local.shape[0] * r_size, *local.shape[1:]))
        work = dist.all_gather_into_tensor(gathered, local, group=group, async_op=True)

        def wait() -> torch.Tensor:
            work.wait()
            return gathered.unsqueeze(0)

        return wait
    chunks = [torch.empty_like(local) for _ in range(r_size)]
    work = dist.all_gather(chunks, local, group=group, async_op=True)

    def wait() -> torch.Tensor:
        work.wait()
        return torch.cat(chunks, dim=1)

    return wait


def packed_window_counts(lengths: tuple[int, ...], window_start: int, window_end: int) -> tuple[int, ...]:
    """Per-sample token counts in ``[window_start, window_end)``, including zeros."""
    if window_end < window_start:
        raise ValueError(f"invalid sequence window [{window_start}, {window_end})")
    counts: list[int] = []
    offset = 0
    for length in lengths:
        counts.append(max(0, min(offset + length, window_end) - max(offset, window_start)))
        offset += length
    return tuple(counts)


def merge_attn_lse_with_lse(
    out_a: torch.Tensor, lse_a: torch.Tensor, out_b: torch.Tensor, lse_b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge two partial attentions and return the combined output plus LSE."""
    max_lse = torch.maximum(lse_a, lse_b)
    weight_a = torch.exp(lse_a - max_lse)
    weight_b = torch.exp(lse_b - max_lse)
    denom = weight_a + weight_b
    merged = (
        (out_a.float() * weight_a.unsqueeze(-1) + out_b.float() * weight_b.unsqueeze(-1)) / denom.unsqueeze(-1)
    ).to(out_a.dtype)
    return merged, max_lse + torch.log(denom)


def merge_attn_lse(out_a: torch.Tensor, lse_a: torch.Tensor, out_b: torch.Tensor, lse_b: torch.Tensor) -> torch.Tensor:
    """Merge two partial attentions with online-softmax LSE. Tensors are TND."""
    max_lse = torch.maximum(lse_a, lse_b)
    weight_a = torch.exp(lse_a - max_lse).unsqueeze(-1)
    weight_b = torch.exp(lse_b - max_lse).unsqueeze(-1)
    return ((out_a.float() * weight_a + out_b.float() * weight_b) / (weight_a + weight_b)).to(out_a.dtype)


def lse_to_ring_stats(lse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Use LSE as the log-weight, with zero mass for non-finite entries."""
    finite = torch.isfinite(lse)
    row_max = torch.where(finite, lse.float(), torch.full_like(lse, float("-inf"), dtype=torch.float32))
    return row_max, finite.float()


def merge_attn_lse_blocks_eager(
    outs: Sequence[torch.Tensor] | torch.Tensor, lses: Sequence[torch.Tensor] | torch.Tensor
) -> torch.Tensor:
    """One-shot LSE merge of ``R`` TND partials. Matches the fused kernel formula."""
    if len(outs) != len(lses) or len(outs) == 0:
        raise ValueError("LSE merge needs one output and one LSE per ring block")
    stacked_out = (outs if isinstance(outs, torch.Tensor) else torch.stack(tuple(outs))).float()
    stacked_lse = (lses if isinstance(lses, torch.Tensor) else torch.stack(tuple(lses))).float()
    top = stacked_lse.amax(dim=0).clamp_min(_LSE_FLOOR)
    weight = torch.exp(stacked_lse - top)
    weight = torch.where(torch.isfinite(stacked_lse), weight, torch.zeros_like(weight))
    weight = weight / weight.sum(dim=0).clamp_min(_LSE_SUM_FLOOR)
    merged = (stacked_out * weight.unsqueeze(-1)).sum(dim=0)
    return merged.to(outs[0].dtype)


def ring_merge_library_paths() -> list[str]:
    """``libcust_opapi.so`` candidates that may export RingAttentionMerge.

    JoyOV2 launch scripts put Laser and the older math vendor on
    ``ASCEND_CUSTOM_OPP_PATH``. Those packages predate the merge operator.
    The installed CANN vendor under ``ASCEND_OPP_PATH`` is searched after
    that list, and ``JOYO_RING_MERGE_OPP`` wins when a host stages its own copy.
    """
    roots: list[str] = []
    override = os.environ.get("JOYO_RING_MERGE_OPP", "").strip()
    if override:
        roots.append(override)
    roots.extend(part for part in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":") if part)
    opp = os.environ.get("ASCEND_OPP_PATH", "").strip()
    vendors = os.path.join(opp, "vendors") if opp else ""
    if vendors and os.path.isdir(vendors):
        preferred = os.path.join(vendors, "custom_xllm_math")
        roots.append(preferred)
        try:
            names = sorted(os.listdir(vendors))
        except OSError:
            names = []
        for name in names:
            path = os.path.join(vendors, name)
            if path != preferred and os.path.isdir(path):
                roots.append(path)
    paths: list[str] = []
    seen: set[str] = set()
    for root in roots:
        path = os.path.join(root, "op_api", "lib", "libcust_opapi.so")
        if path not in seen:
            seen.add(path)
            paths.append(path)
    return paths


class _RingMergeOp:
    """aclnnRingAttentionMerge: one-shot merge of aligned output and statistics rows."""

    def __init__(self) -> None:
        library = None
        loaded_from = ""
        for path in ring_merge_library_paths():
            if not os.path.isfile(path):
                continue
            library = ctypes.CDLL(path)
            if hasattr(library, "aclnnRingAttentionMergeGetWorkspaceSize"):
                loaded_from = path
                break
            library = None
        if library is None:
            raise RuntimeError("no operator package provides RingAttentionMerge")
        self.library_path = loaded_from
        opapi = ctypes.CDLL("libopapi.so")
        opapi.aclCreateTensor.restype = ctypes.c_void_p
        opapi.aclCreateTensor.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint64,
            ctypes.c_void_p,
        ]
        opapi.aclDestroyTensor.restype = ctypes.c_int32
        opapi.aclDestroyTensor.argtypes = [ctypes.c_void_p]
        self._create = opapi.aclCreateTensor
        self._destroy = opapi.aclDestroyTensor
        self.get_workspace = library.aclnnRingAttentionMergeGetWorkspaceSize
        self.get_workspace.restype = ctypes.c_int32
        self.get_workspace.argtypes = [ctypes.c_void_p] * 4 + [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.execute = library.aclnnRingAttentionMerge
        self.execute.restype = ctypes.c_int32
        self.execute.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]
        self.scratch: dict[torch.device, torch.Tensor] = {}

    def _tensor(self, tensor: torch.Tensor) -> int:
        dims = tuple(tensor.shape)
        strides, running = [1] * len(dims), 1
        for index in range(len(dims) - 1, -1, -1):
            strides[index] = running
            running *= dims[index]
        handle = self._create(
            (ctypes.c_int64 * len(dims))(*dims),
            len(dims),
            _ACL_DTYPES[tensor.dtype],
            (ctypes.c_int64 * len(dims))(*strides),
            0,
            0,
            (ctypes.c_int64 * len(dims))(*dims),
            len(dims),
            ctypes.c_void_p(tensor.data_ptr()),
        )
        if not handle:
            raise RuntimeError("aclCreateTensor failed for RingAttentionMerge")
        return handle

    def __call__(
        self, partial_out: torch.Tensor, row_max: torch.Tensor, row_sum: torch.Tensor, out: torch.Tensor
    ) -> None:
        handles = [self._tensor(tensor) for tensor in (partial_out, row_max, row_sum, out)]
        size, executor = ctypes.c_uint64(0), ctypes.c_void_p()
        code = self.get_workspace(*handles, ctypes.byref(size), ctypes.byref(executor))
        scratch = self.scratch.get(out.device)
        if code == 0 and (scratch is None or scratch.numel() < size.value):
            scratch = torch.empty(max(1, size.value), dtype=torch.uint8, device=out.device)
            self.scratch[out.device] = scratch
        if code == 0:
            code = self.execute(
                ctypes.c_void_p(scratch.data_ptr()),
                size.value,
                executor,
                ctypes.c_void_p(torch.npu.current_stream(out.device).npu_stream),
            )
        for handle in handles:
            self._destroy(handle)
        if code != 0:
            raise RuntimeError(f"aclnnRingAttentionMerge failed: {code}")


def _ring_merge_op() -> _RingMergeOp | None:
    global _MERGE_OP, _MERGE_OP_MISSING
    if os.environ.get("XLLM_JOYO_USP_FUSED_MERGE", "1").strip() == "0":
        return None
    if _MERGE_OP is None and not _MERGE_OP_MISSING:
        try:
            _MERGE_OP = _RingMergeOp()
            logger.info("JoyOV2 USP LSE merge uses RingAttentionMerge from %s", _MERGE_OP.library_path)
        except (OSError, RuntimeError, AttributeError) as exc:
            _MERGE_OP_MISSING = True
            logger.warning("JoyOV2 USP LSE merge stays eager: %s", exc)
    return _MERGE_OP


def _merge_attn_lse_blocks_fused(operator: _RingMergeOp, partials: torch.Tensor, lses: torch.Tensor) -> torch.Tensor:
    # RingAttentionMerge flattens its two middle axes. Keep [R, T, H, D]
    # throughout, with the same [T, H] row order for the statistics.
    row_max, row_sum = lse_to_ring_stats(lses)
    merged = torch.empty_like(partials[0])
    operator(partials, row_max, row_sum, merged)
    return merged


def merge_attn_lse_blocks(
    outs: Sequence[torch.Tensor] | torch.Tensor, lses: Sequence[torch.Tensor] | torch.Tensor
) -> torch.Tensor:
    """Merge ring partials with RingAttentionMerge when the package provides it."""
    if len(outs) != len(lses) or len(outs) == 0:
        raise ValueError("LSE merge needs one output and one LSE per ring block")
    if len(outs) == 1:
        return outs[0]
    operator = _ring_merge_op()
    sample = outs[0]
    cols = int(sample.size(-1))
    can_fuse = (
        operator is not None
        and sample.device.type == "npu"
        and sample.dtype == torch.bfloat16
        and sample.dim() == 3
        and sample.size(0) > 0
        and sample.size(1) > 0
        and _MERGE_MIN_COLS <= cols <= _MERGE_MAX_COLS
        and cols % _MERGE_MIN_COLS == 0
        and 1 < len(outs) <= _MERGE_MAX_BLOCKS
    )
    if not can_fuse:
        return merge_attn_lse_blocks_eager(outs, lses)
    try:
        partials = outs if isinstance(outs, torch.Tensor) else torch.stack(tuple(outs))
        stats = lses if isinstance(lses, torch.Tensor) else torch.stack(tuple(lses))
        return _merge_attn_lse_blocks_fused(operator, partials.contiguous(), stats.contiguous())
    except RuntimeError as exc:
        global _MERGE_OP, _MERGE_OP_MISSING
        _MERGE_OP = None
        _MERGE_OP_MISSING = True
        logger.warning("RingAttentionMerge failed (%s); using eager LSE merge", exc)
        return merge_attn_lse_blocks_eager(outs, lses)


def usp_ring_p2p_enabled(r_size: int) -> bool:
    """P2P ring exchange is for R>2. Two-rank rings stay on all-gather."""
    if r_size <= 2:
        return False
    return os.environ.get("XLLM_JOYO_USP_RING_P2P", "1").strip() != "0"


def ring_send_stream(device: torch.device) -> torch.Stream:
    """Side stream that forwards a ring KV block to the next rank."""
    streams = getattr(_RING_STREAMS, "send_by_device", None)
    if streams is None:
        streams = _RING_STREAMS.send_by_device = {}
    if device not in streams:
        streams[device] = torch.npu.Stream(device=device)
    return streams[device]


def _open_ring_links(device: torch.device) -> None:
    """Open HCCL P2P links once. Even ranks send first so the ring cannot deadlock."""
    key = (USP_R_GROUP, str(device))
    if key in _LINKED_RINGS:
        return
    rank = collectives.named_group_rank(USP_R_GROUP, device)
    size = collectives.named_group_size(USP_R_GROUP, device)
    token = torch.zeros(1, dtype=torch.int32, device=device)
    previous, following = (rank - 1) % size, (rank + 1) % size
    if rank % 2 == 0:
        collectives.send(token, following, USP_R_GROUP)
        collectives.recv(token, previous, USP_R_GROUP)
    else:
        collectives.recv(token, previous, USP_R_GROUP)
        collectives.send(token, following, USP_R_GROUP)
    _LINKED_RINGS.add(key)


def _prepare_ring_payload(packed: torch.Tensor) -> tuple[torch.Tensor, int]:
    if packed.device.type == "npu" and int(packed.shape[1]) < HCCL_AICPU_MIN_ROWS:
        return _pack_short_gather(packed, 1, HCCL_AICPU_MIN_ROWS)
    return packed.contiguous(), 0


def _restore_ring_payload(payload: torch.Tensor, header_rows: int) -> torch.Tensor:
    if header_rows <= 0:
        return payload
    return _unpack_short_gather([payload], 1, header_rows, HCCL_AICPU_MIN_ROWS)


class RingP2PExchange:
    """Forward packed KV around the USP ring, one hop at a time.

    Two receive buffers alternate. The hop posted at step ``s`` lands in
    ``recv_bufs[s % 2]``, and the block it delivers is copied out and forwarded
    at step ``s + 1``. That buffer is next written by the hop of step ``s + 2``,
    which is posted after step ``s + 1`` waited for its forward, so a receive
    never overwrites a block that is still being read, whatever the ring width.
    """

    def __init__(self, packed: torch.Tensor) -> None:
        self.device = packed.device
        self.rank = collectives.named_group_rank(USP_R_GROUP, packed.device)
        self.size = collectives.named_group_size(USP_R_GROUP, packed.device)
        self.payload, self.header_rows = _prepare_ring_payload(packed)
        self.recv_bufs = [torch.empty_like(self.payload), torch.empty_like(self.payload)]
        self.send_stream = ring_send_stream(packed.device)
        self.recv_stream = ring_side_stream(packed.device)
        self._send_work = None
        self._recv_work = None
        self._landing = 0  # index in recv_bufs that the posted hop lands in
        self._inflight: torch.Tensor | None = None
        _open_ring_links(packed.device)

    def start(self, payload: torch.Tensor) -> None:
        """Post the next hop and return so attention can run on the main stream."""
        ready = torch.npu.Event()
        ready.record(torch.npu.current_stream(self.device))
        following, previous = (self.rank + 1) % self.size, (self.rank - 1) % self.size
        payload = payload.contiguous()
        recv_buf = self.recv_bufs[self._landing]
        payload.record_stream(self.send_stream)
        recv_buf.record_stream(self.recv_stream)
        self._inflight = payload
        with torch.npu.stream(self.recv_stream):
            self.recv_stream.wait_event(ready)
            self._recv_work = collectives.irecv(recv_buf, previous, USP_R_GROUP)
        with torch.npu.stream(self.send_stream):
            self.send_stream.wait_event(ready)
            self._send_work = collectives.isend(payload, following, USP_R_GROUP)

    def wait(self) -> torch.Tensor:
        if self._recv_work is None or self._send_work is None:
            raise RuntimeError("USP ring P2P wait called before a hop was posted")
        self._send_work.wait()
        self._recv_work.wait()
        self._send_work = None
        self._recv_work = None
        recv_buf = self.recv_bufs[self._landing]
        self._landing = 1 - self._landing
        current = torch.npu.current_stream(self.device)
        current.wait_stream(self.recv_stream)
        recv_buf.record_stream(current)
        return _restore_ring_payload(recv_buf, self.header_rows).contiguous()


def packed_attn_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_counts: tuple[int, ...],
    kv_counts: tuple[int, ...],
    laser_min_rows: int = HCCL_AICPU_MIN_ROWS,
    *,
    output: torch.Tensor | None = None,
    stats: torch.Tensor | None = None,
    force_fa: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write one ring partial and its [tokens, heads] LSE in packed sample order."""
    query, key, value = q.squeeze(0), k.squeeze(0), v.squeeze(0)
    if output is None:
        output = torch.empty_like(query, dtype=torch.float32 if q.dtype == torch.float16 else q.dtype)
    if stats is None:
        stats = query.new_empty(query.shape[:2], dtype=torch.float32)
    q_off = kv_off = 0
    for q_rows, kv_rows in zip(q_counts, kv_counts, strict=True):
        q_end, kv_end = q_off + q_rows, kv_off + kv_rows
        if q_rows:
            dst = output[q_off:q_end]
            lse = stats[q_off:q_end]
            if not kv_rows:
                dst.zero_()
                lse.fill_(float("-inf"))
            else:
                chunk_q = query[q_off:q_end].contiguous()
                chunk_k = key[kv_off:kv_end].contiguous()
                chunk_v = value[kv_off:kv_end].contiguous()
                laser = (not force_fa) and min(q_rows, kv_rows) >= laser_min_rows
                if laser and q.dtype == torch.bfloat16:
                    log_sum = kernels.laser_attention_bsnd_out(
                        chunk_q, chunk_k, chunk_v, dst.unsqueeze(0), return_lse=True
                    )
                else:
                    attend = kernels.laser_attention_tnd_rect_lse if laser else kernels.fusion_attention_lse
                    part, log_sum = attend(chunk_q, chunk_k, chunk_v)
                    dst.copy_(part)
                lse.copy_(log_sum)
        q_off, kv_off = q_end, kv_end
    if q_off < query.size(0):
        output[q_off:].zero_()
        stats[q_off:].fill_(float("-inf"))
    return output.unsqueeze(0), stats


def run_usp_ring_laser(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lengths: tuple[int, ...],
    wait_ring: Callable[[], torch.Tensor] | None,
    comm: torch.Stream | None,
    laser_min_rows: int = HCCL_AICPU_MIN_ROWS,
    *,
    force_fa: bool = False,
) -> torch.Tensor:
    """Local shard overlapping the ring KV gather, then each remote shard + LSE merge.

    R=2 keeps the ring all-gather. R>2 forwards KV with point-to-point hops
    and overlaps each hop with the attention of the block already in hand.
    Partials merge through RingAttentionMerge when that operator is present.
    """
    host_len = q.size(1)
    r_rank = collectives.named_group_rank(USP_R_GROUP, q.device)
    r_size = collectives.named_group_size(USP_R_GROUP, q.device)
    q_start = r_rank * host_len
    q_counts = packed_window_counts(lengths, q_start, q_start + host_len)
    # Laser writes each block into the final merge buffer. Only the small
    # per-head LSE view changes layout, never the [T, H, D] partials.
    dtype = torch.float32 if q.dtype == torch.float16 else q.dtype
    partials = q.new_empty((r_size, *q.shape[1:]), dtype=dtype)
    stats = q.new_empty(partials.shape[:-1], dtype=torch.float32)

    def _attend(block: int, peer: int, peer_k: torch.Tensor, peer_v: torch.Tensor) -> None:
        start = peer * host_len
        kv_counts = packed_window_counts(lengths, start, start + host_len)
        packed_attn_lse(
            q,
            peer_k,
            peer_v,
            q_counts,
            kv_counts,
            laser_min_rows,
            output=partials[block],
            stats=stats[block],
            force_fa=force_fa,
        )

    if usp_ring_p2p_enabled(r_size):
        packed = pack_ring_kv(k, v)
        exchange = RingP2PExchange(packed)
        for step in range(r_size):
            if step + 1 < r_size:
                exchange.start(exchange.payload if step == 0 else _prepare_ring_payload(packed)[0])
            _attend(step, (r_rank - step) % r_size, *ring_kv_views(packed))
            if step + 1 < r_size:
                packed = exchange.wait()
    else:
        _attend(0, r_rank, k, v)
        if wait_ring is None:
            raise RuntimeError("USP ring Laser missing pending ring KV gather")
        current = torch.npu.current_stream(q.device)
        if comm is not None:
            current.wait_stream(comm)
        full = wait_ring()
        full.record_stream(current)
        block = 1
        for peer, packed in enumerate(full.split(host_len, dim=1)):
            if peer != r_rank:
                _attend(block, peer, *ring_kv_views(packed))
                block += 1
    return merge_attn_lse_blocks(partials, stats).unsqueeze(0)


def cross_host_te_role(sp_mode: str, device: torch.device) -> str | None:
    """Who runs the in-process text encoder on multi-host USP.

    Host A is ring rank 0 and encodes. Later hosts must not enter Qwen TP:
    that communicator stamps the remote global ranks onto the local devices
    and dies in the first AICPU allgather. Embeddings move across the ring
    group instead. Single-host modes return ``None`` so every rank encodes
    locally.
    """
    topology = parse_usp_mode(sp_mode)
    if topology is None or not topology.cross_host:
        return None
    if collectives.named_group(USP_R_GROUP, device) is None:
        raise RuntimeError("cross-host text-encoder sync requires dit_usp_r")
    if collectives.named_group_size(USP_R_GROUP, device) != topology.r_size:
        raise RuntimeError(
            f"cross-host text-encoder sync requires dit_usp_r size {topology.r_size}, "
            f"got {collectives.named_group_size(USP_R_GROUP, device)}"
        )
    return "owner" if collectives.named_group_rank(USP_R_GROUP, device) == 0 else "replica"


def _cross_host_te_tick() -> int:
    global _CROSS_HOST_TE_TICK
    _CROSS_HOST_TE_TICK += 1
    return _CROSS_HOST_TE_TICK


def _default_store():
    import torch.distributed as dist

    if not dist.is_initialized():
        raise RuntimeError("cross-host text-encoder store sync requires an initialized process group")
    return dist.distributed_c10d._get_default_store()


def _dtype_from_name(name: str) -> torch.dtype:
    dtype = getattr(torch, name.replace("torch.", ""), None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unsupported cross-host text-encoder store dtype {name}")
    return dtype


def _tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    cpu = tensor.detach().to("cpu").contiguous()
    header = json.dumps({"shape": list(cpu.shape), "dtype": str(cpu.dtype)}).encode("utf-8")
    if cpu.dtype in (torch.bfloat16, torch.float16):
        body = cpu.view(torch.int16).numpy().tobytes()
    else:
        body = cpu.numpy().tobytes()
    return len(header).to_bytes(4, "little") + header + body


def _tensor_from_bytes(payload: bytes) -> torch.Tensor:
    if len(payload) < 4:
        raise ValueError("cross-host text-encoder store payload is truncated")
    header_size = int.from_bytes(payload[:4], "little")
    start = 4 + header_size
    if header_size < 0 or start > len(payload):
        raise ValueError("cross-host text-encoder store payload header is invalid")
    header = json.loads(payload[4:start].decode("utf-8"))
    dtype = _dtype_from_name(str(header["dtype"]))
    shape = tuple(header["shape"])
    buf = bytearray(payload[start:])
    if dtype in (torch.bfloat16, torch.float16):
        tensor = torch.frombuffer(buf, dtype=torch.int16).view(dtype)
    else:
        tensor = torch.frombuffer(buf, dtype=dtype)
    return tensor.reshape(shape).clone()


def _cross_host_prompt_sync_scope(device: torch.device) -> tuple[str, int, bool, int]:
    """Return ``(scope_id, r_rank, is_writer, expected_readers)`` for prompt sync.

    When full USP groups (``dit_sp``, ``dit_usp_u``, ``dit_usp_r``) are active,
    all ranks in an SP cohort share one store key: only ``u_rank == 0`` on
    host 0 serializes and publishes once, host 0 peers return their local
    tensors without touching the store, and all ``u_size * (r_size - 1)``
    remote replicas read that shared entry. When only ``dit_usp_r`` is present,
    fall back to the ring-pair key.
    """
    pair = collectives.named_group_ranks(USP_R_GROUP, device)
    r_size = collectives.named_group_size(USP_R_GROUP, device)
    if len(pair) != r_size or r_size < 2:
        raise RuntimeError(f"cross-host text-encoder sync requires dit_usp_r ranks {r_size}, got {pair}")
    r_rank = collectives.named_group_rank(USP_R_GROUP, device)
    u_group = collectives.named_group(USP_U_GROUP, device)
    if u_group is not None:
        u_size = collectives.named_group_size(USP_U_GROUP, device)
        sp_ranks = collectives.named_group_ranks("dit_sp", device)
        if u_size > 1 and len(sp_ranks) == u_size * r_size:
            u_rank = collectives.named_group_rank(USP_U_GROUP, device)
            return f"sp-{sp_ranks[0]}-{sp_ranks[-1]}", r_rank, (r_rank == 0 and u_rank == 0), u_size * (r_size - 1)
    return "-".join(str(rank) for rank in pair), r_rank, r_rank == 0, r_size - 1


def sync_cross_host_prompt_embeds(
    embeds: torch.Tensor | None,
    seqlens: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    text_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy host-A prompt embeds onto remote USP hosts via TCPStore.

    ``seqlens`` is known-size on both sides (one entry per prompt). Host-B HCCL
    AICPU allgather/broadcast dies with RankID:-1 on ring pairs, and Gloo
    connectFullMesh times out on IPv6 link-local addresses. The Python world
    already has a cross-host TCPStore from process-group init.

    Each tick uses a fresh prefix shared across the SP cohort so only host-0
    ``u_rank == 0`` writes once and host-0 ranks keep their local device
    tensors directly. Replicas copy both values, then the last replica deletes
    ``seqlens``, ``embeds`` and the reader counter.
    """
    if seqlens.dim() != 1 or seqlens.numel() == 0:
        raise ValueError(f"cross-host text-encoder seqlens must be a nonempty 1-D tensor, got {tuple(seqlens.shape)}")
    n_prompts = int(seqlens.numel())
    scope, r_rank, is_writer, expected_readers = _cross_host_prompt_sync_scope(device)
    tick = _cross_host_te_tick()
    prefix = f"xllm/joyo/usp/enc/{scope}/{tick}"
    if r_rank == 0:
        if embeds is None:
            raise ValueError("cross-host text-encoder owner must provide prompt embeds")
        if embeds.ndim != 2 or embeds.shape[1] != text_dim:
            raise ValueError(f"cross-host text-encoder embeds must be [T, {text_dim}], got {tuple(embeds.shape)}")
        local_embeds = embeds.detach()
        if local_embeds.device != device or local_embeds.dtype != dtype:
            local_embeds = local_embeds.to(device=device, dtype=dtype)
        local_seqlens = seqlens.detach()
        if local_seqlens.device != device or local_seqlens.dtype != torch.int32:
            local_seqlens = local_seqlens.to(device=device, dtype=torch.int32)
        if is_writer:
            seq_cpu = local_seqlens.to(device="cpu", dtype=torch.int32).contiguous()
            emb_cpu = local_embeds.to(device="cpu", dtype=dtype).contiguous()
            total = int(seq_cpu.sum().item())
            if emb_cpu.shape != (total, text_dim):
                raise ValueError(
                    f"cross-host text-encoder embeds must be [{total}, {text_dim}], got {tuple(emb_cpu.shape)}"
                )
            store = _default_store()
            store.set(f"{prefix}/seqlens", _tensor_to_bytes(seq_cpu))
            store.set(f"{prefix}/embeds", _tensor_to_bytes(emb_cpu))
        return local_embeds, local_seqlens

    store = _default_store()
    store.wait([f"{prefix}/seqlens", f"{prefix}/embeds"])
    seq_cpu = _tensor_from_bytes(store.get(f"{prefix}/seqlens"))
    emb_cpu = _tensor_from_bytes(store.get(f"{prefix}/embeds"))
    if seq_cpu.dim() != 1 or seq_cpu.numel() != n_prompts:
        raise ValueError(
            f"cross-host text-encoder replica seqlens must have {n_prompts} entries, got {tuple(seq_cpu.shape)}"
        )
    if emb_cpu.ndim != 2 or emb_cpu.shape[1] != text_dim:
        raise ValueError(f"cross-host text-encoder replica embeds must be [T, {text_dim}], got {tuple(emb_cpu.shape)}")
    # The last replica retires this tick only after every partner has copied
    # both payloads. Tick-specific keys let the next request start immediately.
    readers_key = f"{prefix}/readers"
    if store.add(readers_key, 1) == expected_readers:
        store.delete_key(f"{prefix}/seqlens")
        store.delete_key(f"{prefix}/embeds")
        store.delete_key(readers_key)
    return emb_cpu.to(device=device, dtype=dtype), seq_cpu.to(device=device, dtype=torch.int32)
