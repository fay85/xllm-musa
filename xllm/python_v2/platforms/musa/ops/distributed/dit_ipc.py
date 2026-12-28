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

"""Single-node MUSA MTLink P2P IPC workspaces for DiT Ulysses SP and 2-rank CFG.

Workspaces returned by ``get_dit_ipc_workspace`` are cached per ``(role, group_name, device)``
for the lifetime of the underlying process group (in xLLM workers, ``communication.register_group``
binds each group for the worker process lifetime). Individual pipelines borrow these shared
workspaces and must not close them independently, and ``DitIpcWorkspace`` intentionally defines
no ``__del__`` so teardown never triggers implicit collectives. If a process-group lifecycle
manager or test fixture destroys and recreates groups in-process, it must coordinate a single
collective ``close()`` across all ranks in the group after all active users exit and before
destroying the old process group.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import socket
import struct
from dataclasses import dataclass
from typing import Literal

import torch
import torch.distributed as dist

from scripts.logger import logger
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed

# Must match kDitIpcMaxRanks in xllm/core/kernels/musa/dit_ipc.cu.
_MAX_DIT_IPC_RANKS = 8
_IPC_HANDLE_BYTES = 64
_NODE_HASH_BYTES = 32
_META_BYTES = _NODE_HASH_BYTES + 5
_MUSA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 1
_CFG_SLOT_BYTES = 2 * 1024 * 1024
_SP_SMALL_QKV_SLOT_BYTES = 60 * 1024 * 1024
_SP_SMALL_OUT_SLOT_BYTES = 20 * 1024 * 1024
_SP_LARGE_QKV_SLOT_BYTES = 108 * 1024 * 1024
_SP_LARGE_OUT_SLOT_BYTES = 36 * 1024 * 1024

_WORKSPACES: dict[tuple[str, str, str], tuple[dist.ProcessGroup, DitIpcWorkspace | None]] = {}


def _align256(size: int) -> int:
    return (size + 255) & ~255


def _pad_rank_pointers(pointers: list[int]) -> torch.Tensor:
    padded = pointers + [0] * (_MAX_DIT_IPC_RANKS - len(pointers))
    with torch.inference_mode(False):
        return torch.tensor(padded, dtype=torch.int64, device=torch.device("cpu"))


def _ensure_16b_aligned_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    contig = tensor.contiguous()
    if contig.numel() > 0 and contig.data_ptr() % 16 != 0:
        return contig.clone()
    return contig


def _read_node_id_hash() -> bytes:
    node_id = ""
    try:
        with open("/etc/machine-id", encoding="utf-8") as handle:
            node_id = handle.read().strip()
    except OSError:
        node_id = ""
    if not node_id:
        node_id = socket.gethostname()
    return hashlib.sha256(node_id.encode("utf-8")).digest()


def _ipc_disabled_by_env(role: Literal["sp", "cfg"]) -> bool:
    if os.environ.get("XLLM_DIT_DISABLE_IPC", "0") == "1":
        return True
    role_env = "XLLM_DIT_DISABLE_SP_IPC" if role == "sp" else "XLLM_DIT_DISABLE_CFG_IPC"
    return os.environ.get(role_env, "0") == "1"


def _sp_push_sync_mode() -> int:
    return 1 if os.environ.get("XLLM_DIT_SP_PUSH_SYNC", "").strip().lower() == "safe" else 0


def _has_dit_ipc_ops() -> bool:
    ops = getattr(torch.ops, "xllm_ops", None)
    return (
        ops is not None
        and hasattr(ops, "dit_ipc_signal_size")
        and hasattr(ops, "dit_ipc_buffer_view")
        and hasattr(ops, "dit_sp_direct_push_qkv")
        and hasattr(ops, "dit_sp_direct_push_attn_out")
        and hasattr(ops, "dit_cfg_ipc_combine_euler")
    )


class _IpcHandle(ctypes.Structure):
    _fields_ = [("data", ctypes.c_byte * _IPC_HANDLE_BYTES)]


class _MusaIpcRuntime:
    """Thin libmusart.so binding for symmetric MUSA IPC buffer lifecycle."""

    def __init__(self) -> None:
        self._runtime = ctypes.CDLL("libmusart.so")
        for name, argtypes in (
            ("musaGetLastError", []),
            ("musaMalloc", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]),
            ("musaMemset", [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]),
            ("musaFree", [ctypes.c_void_p]),
            ("musaIpcGetMemHandle", [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]),
            ("musaIpcOpenMemHandle", [ctypes.POINTER(ctypes.c_void_p), _IpcHandle, ctypes.c_uint]),
            ("musaIpcCloseMemHandle", [ctypes.c_void_p]),
            ("musaDeviceCanAccessPeer", [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]),
        ):
            fn = getattr(self._runtime, name)
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int

    def _ok(self, rc: int) -> bool:
        if rc != 0:
            # Clear the thread-local sticky runtime error so MCCL/PyTorch fallback ops do not inherit it.
            self._runtime.musaGetLastError()
            return False
        return True

    def can_access_peer(self, device_index: int, peer_device_index: int) -> bool:
        can_access = ctypes.c_int(0)
        rc = int(self._runtime.musaDeviceCanAccessPeer(ctypes.byref(can_access), device_index, peer_device_index))
        return self._ok(rc) and can_access.value != 0

    def allocate_zeroed(self, size: int) -> tuple[int, bytes] | None:
        if size <= 0:
            return None
        ptr = ctypes.c_void_p()
        if not self._ok(int(self._runtime.musaMalloc(ctypes.byref(ptr), size))) or not ptr.value:
            return None
        if not self._ok(int(self._runtime.musaMemset(ptr, 0, size))):
            self._ok(int(self._runtime.musaFree(ptr)))
            return None
        handle = _IpcHandle()
        if not self._ok(int(self._runtime.musaIpcGetMemHandle(ctypes.byref(handle), ptr))):
            self._ok(int(self._runtime.musaFree(ptr)))
            return None
        return int(ptr.value), bytes(handle)

    def open_handle(self, handle: bytes) -> int | None:
        if len(handle) != _IPC_HANDLE_BYTES:
            return None
        ptr = ctypes.c_void_p()
        raw = _IpcHandle.from_buffer_copy(handle)
        rc = int(self._runtime.musaIpcOpenMemHandle(ctypes.byref(ptr), raw, _MUSA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS))
        if not self._ok(rc) or not ptr.value:
            return None
        return int(ptr.value)

    def close_handle(self, pointer: int) -> bool:
        rc = int(self._runtime.musaIpcCloseMemHandle(ctypes.c_void_p(pointer)))
        if not self._ok(rc):
            logger.error("MUSA DiT IPC close handle failed for pointer %d: rc=%d", pointer, rc)
            return False
        return True

    def free(self, pointer: int) -> None:
        rc = int(self._runtime.musaFree(ctypes.c_void_p(pointer)))
        if not self._ok(rc):
            logger.error("MUSA DiT IPC free failed for pointer %d: rc=%d", pointer, rc)


@dataclass(frozen=True, slots=True)
class SpDirectSlot:
    """Layout offsets and barrier phases for one double-buffered SP direct push pair."""

    pair: int
    qkv_base_bytes: int
    out_base_bytes: int
    k_rel_bytes: int
    v_rel_bytes: int
    phase_qkv: int
    phase_out: int
    h_loc: int
    s_loc: int
    s_tot: int
    kv_len: int
    head_dim: int
    qkv_slot_bytes: int
    out_slot_bytes: int


class DitIpcWorkspace:
    """Symmetric single-node MTLink IPC staging + signal workspace for DiT collectives."""

    def __init__(
        self,
        *,
        role: Literal["sp", "cfg"],
        device: torch.device,
        rank: int,
        world_size: int,
        staging_bytes: int,
        peer_staging: torch.Tensor,
        peer_signals: torch.Tensor,
        direct_qkv_slot_bytes: int,
        direct_out_slot_bytes: int,
        cfg_slot_bytes: int,
        sync_mode: int,
        runtime: _MusaIpcRuntime | None,
        owned_pointers: list[int],
        opened_pointers: list[int],
        cache_key: tuple[str, str, str] | None = None,
        group: dist.ProcessGroup | None = None,
    ) -> None:
        self.role = role
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.staging_bytes = staging_bytes
        with torch.inference_mode(False):
            self.peer_staging = peer_staging.clone() if peer_staging.is_inference() else peer_staging
            self.peer_signals = peer_signals.clone() if peer_signals.is_inference() else peer_signals
        self.direct_qkv_slot_bytes = direct_qkv_slot_bytes
        self.direct_out_slot_bytes = direct_out_slot_bytes
        self.pair_stride_bytes = direct_qkv_slot_bytes + direct_out_slot_bytes
        self.cfg_slot_bytes = cfg_slot_bytes
        self.sync_mode = sync_mode
        self._runtime = runtime
        self._owned_pointers = list(owned_pointers)
        self._opened_pointers = list(opened_pointers)
        self._cache_key = cache_key
        self._group = group
        self._direct_pair = 0
        self._close_handles_ok = True
        self._all_peers_closed: bool | None = None
        self._closing = False
        self._closed = False

    def _require_open(self) -> None:
        if self._closed or self._closing:
            raise RuntimeError("DitIpcWorkspace is closed or closing")

    def can_direct_push_sp(
        self,
        *,
        num_heads: int,
        head_dim: int,
        s_loc: int,
        prefix: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> bool:
        if (
            self._closed
            or self._closing
            or self.role != "sp"
            or device != self.device
            or dtype != torch.bfloat16
            or head_dim != 128
            or not 0 < num_heads <= 32
            or num_heads % self.world_size != 0
            or s_loc <= 0
            or prefix < 0
            or self.staging_bytes < 2 * self.pair_stride_bytes
        ):
            return False
        h_loc = num_heads // self.world_size
        s_tot = self.world_size * s_loc
        kv_len = prefix + s_tot
        q_bytes = _align256(h_loc * s_tot * head_dim * 2)
        kv_bytes = _align256(h_loc * kv_len * head_dim * 2)
        out_bytes = s_loc * num_heads * head_dim * 2
        return (q_bytes + 2 * kv_bytes <= self.direct_qkv_slot_bytes) and (out_bytes <= self.direct_out_slot_bytes)

    def next_sp_direct_slot(self, *, h_loc: int, s_loc: int, prefix: int, head_dim: int = 128) -> SpDirectSlot:
        self._require_open()
        num_heads = h_loc * self.world_size
        if not self.can_direct_push_sp(
            num_heads=num_heads,
            head_dim=head_dim,
            s_loc=s_loc,
            prefix=prefix,
            dtype=torch.bfloat16,
            device=self.device,
        ):
            raise ValueError(
                f"SP direct slot parameters exceed workspace capacity: h_loc={h_loc}, s_loc={s_loc}, "
                f"prefix={prefix}, head_dim={head_dim}, world_size={self.world_size}"
            )
        # Never reset pair mid-stream: monotonic alternation keeps even odd-layer models race-free.
        pair = self._direct_pair & 1
        self._direct_pair += 1
        s_tot = self.world_size * s_loc
        kv_len = prefix + s_tot
        q_bytes = _align256(h_loc * s_tot * head_dim * 2)
        kv_bytes = _align256(h_loc * kv_len * head_dim * 2)
        qkv_base = self.pair_stride_bytes if pair else 0
        out_base = qkv_base + self.direct_qkv_slot_bytes
        return SpDirectSlot(
            pair=pair,
            qkv_base_bytes=qkv_base,
            out_base_bytes=out_base,
            k_rel_bytes=q_bytes,
            v_rel_bytes=q_bytes + kv_bytes,
            phase_qkv=2 if pair else 0,
            phase_out=3 if pair else 1,
            h_loc=h_loc,
            s_loc=s_loc,
            s_tot=s_tot,
            kv_len=kv_len,
            head_dim=head_dim,
            qkv_slot_bytes=self.direct_qkv_slot_bytes,
            out_slot_bytes=self.direct_out_slot_bytes,
        )

    def direct_push_qkv(
        self,
        projected: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        k_prefix: torch.Tensor,
        v_prefix: torch.Tensor,
        *,
        slot: SpDirectSlot,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._require_open()
        if self.role != "sp":
            raise ValueError(f"direct_push_qkv requires role='sp', got {self.role!r}")
        if isinstance(eps, bool) or not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"direct_push_qkv eps must be finite and positive, got {eps!r}")
        num_heads = slot.h_loc * self.world_size
        prefix = slot.kv_len - slot.s_tot
        q_bytes = slot.h_loc * slot.s_tot * slot.head_dim * 2
        kv_bytes = slot.h_loc * slot.kv_len * slot.head_dim * 2
        expected_proj = (1, slot.s_loc, 3 * num_heads * slot.head_dim)
        expected_prefix = (1, slot.h_loc, prefix, slot.head_dim)
        if (
            slot.s_loc <= 0
            or slot.s_tot != slot.s_loc * self.world_size
            or prefix < 0
            or not self.can_direct_push_sp(
                num_heads=num_heads,
                head_dim=slot.head_dim,
                s_loc=slot.s_loc,
                prefix=prefix,
                dtype=torch.bfloat16,
                device=self.device,
            )
            or projected.shape != expected_proj
            or projected.dtype != torch.bfloat16
            or projected.device != self.device
            or k_prefix.shape != expected_prefix
            or v_prefix.shape != expected_prefix
            or k_prefix.dtype != torch.bfloat16
            or v_prefix.dtype != torch.bfloat16
            or k_prefix.device != self.device
            or v_prefix.device != self.device
            or q_norm_weight.shape != (slot.head_dim,)
            or k_norm_weight.shape != (slot.head_dim,)
            or q_norm_weight.dtype != torch.bfloat16
            or k_norm_weight.dtype != torch.bfloat16
            or q_norm_weight.device != self.device
            or k_norm_weight.device != self.device
            or cosine.shape != (slot.s_loc, slot.head_dim // 2)
            or sine.shape != (slot.s_loc, slot.head_dim // 2)
            or cosine.dtype != torch.float32
            or sine.dtype != torch.float32
            or cosine.device != self.device
            or sine.device != self.device
            or slot.phase_qkv not in (0, 1, 2, 3)
            or slot.qkv_base_bytes < 0
            or slot.qkv_base_bytes % 16 != 0
            or slot.k_rel_bytes % 16 != 0
            or slot.v_rel_bytes % 16 != 0
            or slot.qkv_slot_bytes <= 0
            or slot.qkv_slot_bytes % 16 != 0
            or slot.qkv_slot_bytes != self.direct_qkv_slot_bytes
            or slot.qkv_base_bytes + slot.qkv_slot_bytes > self.staging_bytes
            or slot.k_rel_bytes < q_bytes
            or slot.v_rel_bytes - slot.k_rel_bytes < kv_bytes
            or slot.qkv_slot_bytes - slot.v_rel_bytes < kv_bytes
        ):
            raise ValueError(
                f"direct_push_qkv inputs do not match slot (expected projected={expected_proj}, "
                f"prefix={expected_prefix}, device={self.device})"
            )
        torch.ops.xllm_ops.dit_sp_direct_push_qkv(
            _ensure_16b_aligned_contiguous(projected),
            _ensure_16b_aligned_contiguous(q_norm_weight),
            _ensure_16b_aligned_contiguous(k_norm_weight),
            _ensure_16b_aligned_contiguous(cosine),
            _ensure_16b_aligned_contiguous(sine),
            _ensure_16b_aligned_contiguous(k_prefix),
            _ensure_16b_aligned_contiguous(v_prefix),
            self.peer_staging,
            self.peer_signals,
            self.rank,
            self.world_size,
            slot.phase_qkv,
            slot.qkv_base_bytes,
            slot.k_rel_bytes,
            slot.v_rel_bytes,
            slot.qkv_slot_bytes,
            self.staging_bytes,
            slot.kv_len,
            float(eps),
            self.sync_mode,
        )
        q_ipc = torch.ops.xllm_ops.dit_ipc_buffer_view(
            self.peer_staging,
            self.rank,
            slot.qkv_base_bytes,
            self.staging_bytes,
            [1, slot.h_loc, slot.s_tot, slot.head_dim],
            self.device,
        )
        k_ipc = torch.ops.xllm_ops.dit_ipc_buffer_view(
            self.peer_staging,
            self.rank,
            slot.qkv_base_bytes + slot.k_rel_bytes,
            self.staging_bytes,
            [1, slot.h_loc, slot.kv_len, slot.head_dim],
            self.device,
        )
        v_ipc = torch.ops.xllm_ops.dit_ipc_buffer_view(
            self.peer_staging,
            self.rank,
            slot.qkv_base_bytes + slot.v_rel_bytes,
            self.staging_bytes,
            [1, slot.h_loc, slot.kv_len, slot.head_dim],
            self.device,
        )
        return q_ipc, k_ipc, v_ipc

    def direct_push_attn_out(
        self,
        head_output: torch.Tensor,
        *,
        slot: SpDirectSlot,
        num_heads: int,
        head_dim: int = 128,
    ) -> torch.Tensor:
        self._require_open()
        expected_shape = (1, slot.h_loc, slot.s_tot, slot.head_dim)
        out_bytes = slot.s_loc * num_heads * slot.head_dim * 2
        if (
            self.role != "sp"
            or slot.s_loc <= 0
            or slot.s_tot != slot.s_loc * self.world_size
            or num_heads <= 0
            or num_heads > 32
            or num_heads != slot.h_loc * self.world_size
            or head_dim != 128
            or head_dim != slot.head_dim
            or slot.phase_out not in (0, 1, 2, 3)
            or head_output.shape != expected_shape
            or head_output.dtype != torch.bfloat16
            or head_output.device != self.device
            or slot.out_base_bytes < 0
            or slot.out_base_bytes % 16 != 0
            or slot.out_slot_bytes <= 0
            or slot.out_slot_bytes % 16 != 0
            or slot.out_slot_bytes != self.direct_out_slot_bytes
            or slot.out_base_bytes + slot.out_slot_bytes > self.staging_bytes
            or out_bytes > slot.out_slot_bytes
        ):
            raise ValueError(
                f"direct_push_attn_out input does not match slot (got shape={tuple(head_output.shape)}, "
                f"dtype={head_output.dtype}, device={head_output.device}; expected {expected_shape} on {self.device})"
            )
        if (
            head_output.stride(3) != 1
            or (slot.h_loc > 1 and head_output.stride(1) % 8 != 0)
            or head_output.stride(2) % 8 != 0
            or (head_output.numel() > 0 and head_output.data_ptr() % 16 != 0)
        ):
            head_output = _ensure_16b_aligned_contiguous(head_output)
        torch.ops.xllm_ops.dit_sp_direct_push_attn_out(
            head_output,
            self.peer_staging,
            self.peer_signals,
            self.rank,
            self.world_size,
            slot.phase_out,
            slot.out_base_bytes,
            slot.out_slot_bytes,
            self.staging_bytes,
            self.sync_mode,
        )
        return torch.ops.xllm_ops.dit_ipc_buffer_view(
            self.peer_staging,
            self.rank,
            slot.out_base_bytes,
            self.staging_bytes,
            [1, slot.s_loc, num_heads * head_dim],
            self.device,
        )

    def can_cfg_combine_euler_sample(self, sample: torch.Tensor) -> bool:
        """Pre-check whether ``sample`` alone is eligible for the fused 2-rank CFG+Euler IPC path."""
        if (
            self._closed
            or self._closing
            or self.role != "cfg"
            or self.world_size != 2
            or torch.is_grad_enabled()
            or sample.device != self.device
            or sample.dtype != torch.bfloat16
        ):
            return False
        numel = sample.numel()
        return (
            numel > 0
            and numel % 8 == 0
            and self.cfg_slot_bytes > 0
            and 2 * self.cfg_slot_bytes <= self.staging_bytes
            and numel * 2 <= self.cfg_slot_bytes
        )

    def can_cfg_combine_euler(self, sample: torch.Tensor, local_noise: torch.Tensor) -> bool:
        """Check whether both ``sample`` and ``local_noise`` satisfy fused 2-rank CFG+Euler IPC."""
        return (
            self.can_cfg_combine_euler_sample(sample)
            and local_noise.device == self.device
            and local_noise.dtype == torch.bfloat16
            and local_noise.shape == sample.shape
        )

    def cfg_combine_euler(
        self,
        sample: torch.Tensor,
        local_noise: torch.Tensor,
        delta_sigma: torch.Tensor,
        cfg_scale: float,
    ) -> torch.Tensor:
        self._require_open()
        if not self.can_cfg_combine_euler(sample, local_noise):
            raise ValueError(
                f"cfg_combine_euler received incompatible tensors: sample=({tuple(sample.shape)}, {sample.dtype}, "
                f"{sample.device}), local_noise=({tuple(local_noise.shape)}, {local_noise.dtype}, {local_noise.device})"
            )
        if isinstance(cfg_scale, bool) or not math.isfinite(cfg_scale) or cfg_scale <= 1.0:
            raise ValueError(f"cfg_combine_euler cfg_scale must be finite and > 1.0, got {cfg_scale!r}")
        if delta_sigma.ndim != 0 or delta_sigma.numel() != 1 or not delta_sigma.is_floating_point():
            raise ValueError(
                f"cfg_combine_euler delta_sigma must be a 0-D float scalar tensor, "
                f"got shape={tuple(delta_sigma.shape)} dtype={delta_sigma.dtype}"
            )
        return torch.ops.xllm_ops.dit_cfg_ipc_combine_euler(
            _ensure_16b_aligned_contiguous(sample),
            _ensure_16b_aligned_contiguous(local_noise),
            delta_sigma.to(device=self.device, dtype=torch.float32).contiguous(),
            float(cfg_scale),
            self.peer_staging,
            self.peer_signals,
            self.rank,
            self.cfg_slot_bytes,
            self.staging_bytes,
        )

    def close(self) -> None:
        """Release IPC handles and device buffers for process-group lifecycle teardown.

        In xLLM workers, cached workspaces live for the worker/process-group lifetime and must not
        be closed by individual pipelines or from ``__del__``. When a process-group lifecycle
        manager or test fixture tears down a group, all ranks in that group must call ``close()``
        together after all users exit and before destroying the group: each rank synchronizes
        local kernels and closes imported IPC handles first, confirms peer handle closure across
        the group, and only then frees its own exported buffers. If the group is no longer active
        or any peer fails to close imported handles, owned exported buffers are not freed to avoid
        undefined driver behavior while still completing local pointer cleanup and cache eviction.
        """
        if self._closed:
            return
        if self._runtime is not None:
            with torch.musa.device(self.device):
                torch.musa.synchronize(self.device)
        # Transition to closing before invalidating remote IPC handles so neither the
        # cache nor existing references can reuse closed peer addresses if collective
        # teardown raises, while still allowing callers to retry close().
        self._closing = True
        with torch.inference_mode(False):
            self.peer_staging.zero_()
            self.peer_signals.zero_()
        if self._cache_key is not None:
            cached = _WORKSPACES.get(self._cache_key)
            if cached is not None and cached[1] is self:
                _WORKSPACES.pop(self._cache_key, None)
        if self._runtime is not None:
            with torch.musa.device(self.device):
                while self._opened_pointers:
                    if self._runtime.close_handle(self._opened_pointers[-1]) is False:
                        self._close_handles_ok = False
                    self._opened_pointers.pop()
            if self._group is None:
                self._all_peers_closed = self._close_handles_ok
            elif self._all_peers_closed is None:
                if _is_process_group_available(self._group):
                    self._all_peers_closed = _all_ranks_ok(self._close_handles_ok, self._group, self.device)
                else:
                    logger.warning(
                        "Process group unavailable during MUSA DiT %s IPC close; "
                        "skipping musaFree because peer handle closure cannot be confirmed",
                        self.role,
                    )
                    self._all_peers_closed = False
            if self._all_peers_closed:
                with torch.musa.device(self.device):
                    while self._owned_pointers:
                        self._runtime.free(self._owned_pointers[-1])
                        self._owned_pointers.pop()
            elif self._owned_pointers:
                logger.error(
                    "Skipping musaFree for %d owned MUSA DiT %s IPC buffer(s) because peer handle close is unconfirmed",
                    len(self._owned_pointers),
                    self.role,
                )
        self._closed = True


def _is_process_group_available(group: dist.ProcessGroup) -> bool:
    if not dist.is_initialized():
        return False
    if isinstance(group, dist.ProcessGroup):
        try:
            dist.get_backend(group)
        except ValueError:
            return False
    return True


def _all_ranks_ok(flag: bool, group: dist.ProcessGroup, device: torch.device) -> bool:
    with torch.inference_mode(False):
        tensor = torch.tensor([1 if flag else 0], dtype=torch.int32, device=device)
        dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=group)
    return int(tensor.item()) == 1


def _all_gather_bytes(payload: bytes, group: dist.ProcessGroup, device: torch.device) -> list[bytes]:
    world_size = group.size()
    length = len(payload)
    with torch.inference_mode(False):
        local = torch.tensor(list(payload), dtype=torch.uint8, device=device)
        gathered = torch.empty((world_size, length), dtype=torch.uint8, device=device)
        dist.all_gather_into_tensor(gathered, local, group=group)
    cpu_rows = gathered.to(device=torch.device("cpu")).contiguous()
    return [bytes(cpu_rows[rank].tolist()) for rank in range(world_size)]


def _build_dit_ipc_workspace(
    *,
    role: Literal["sp", "cfg"],
    group_name: str,
    group: dist.ProcessGroup,
    device: torch.device,
    cache_key: tuple[str, str, str] | None = None,
) -> DitIpcWorkspace | None:
    rank = group.rank()
    world_size = group.size()
    my_dev = device.index
    local_ready = my_dev is not None and not _ipc_disabled_by_env(role) and _has_dit_ipc_ops()
    runtime: _MusaIpcRuntime | None = None
    if local_ready:
        try:
            runtime = _MusaIpcRuntime()
        except (OSError, AttributeError) as exc:
            logger.warning("MUSA DiT %s IPC runtime init failed (%s); using MCCL", role, exc)
            local_ready = False
    if not _all_ranks_ok(local_ready, group, device):
        return None
    assert runtime is not None and my_dev is not None

    # 1) Verify every rank in this group sits on the same physical host with distinct P2P GPUs,
    # and agree on the strictest requested sync_mode across ranks.
    my_node_hash = _read_node_id_hash()
    local_sync = _sp_push_sync_mode() if role == "sp" else 0
    local_meta = my_node_hash + struct.pack("<iB", my_dev, local_sync)
    all_meta = _all_gather_bytes(local_meta, group, device)
    local_p2p_ok = True
    agreed_sync_mode = local_sync
    for peer_rank, peer_meta in enumerate(all_meta):
        if len(peer_meta) != _META_BYTES:
            local_p2p_ok = False
            break
        peer_hash = peer_meta[:_NODE_HASH_BYTES]
        peer_dev, peer_sync = struct.unpack("<iB", peer_meta[_NODE_HASH_BYTES:])
        agreed_sync_mode = max(agreed_sync_mode, int(peer_sync != 0))
        if peer_hash != my_node_hash:
            local_p2p_ok = False
            break
        if peer_rank != rank and (peer_dev == my_dev or not runtime.can_access_peer(my_dev, peer_dev)):
            local_p2p_ok = False
            break

    if not _all_ranks_ok(local_p2p_ok, group, device):
        logger.info(
            "MUSA DiT %s IPC disabled (multi-node or P2P unavailable): group=%s world_size=%d",
            role,
            group_name,
            world_size,
        )
        return None

    # 2) Allocate symmetric signal and staging buffers on every rank.
    signal_bytes = max(int(torch.ops.xllm_ops.dit_ipc_signal_size()), 4096)
    if role == "cfg":
        direct_qkv_slot_bytes = 0
        direct_out_slot_bytes = 0
        cfg_slot_bytes = _CFG_SLOT_BYTES
        staging_bytes = 2 * cfg_slot_bytes
    else:
        cfg_slot_bytes = 0
        if world_size <= 4:
            direct_qkv_slot_bytes = _SP_LARGE_QKV_SLOT_BYTES
            direct_out_slot_bytes = _SP_LARGE_OUT_SLOT_BYTES
        else:
            direct_qkv_slot_bytes = _SP_SMALL_QKV_SLOT_BYTES
            direct_out_slot_bytes = _SP_SMALL_OUT_SLOT_BYTES
        staging_bytes = 2 * (direct_qkv_slot_bytes + direct_out_slot_bytes)

    owned_pointers: list[int] = []
    opened_pointers: list[int] = []
    handles_exchanged = False
    rolled_back = False

    def _rollback(*, sync_peers: bool = False, allow_free_owned: bool = True) -> None:
        nonlocal rolled_back
        rolled_back = True
        all_closed = allow_free_owned and not sync_peers
        try:
            close_ok = True
            with torch.musa.device(device):
                while opened_pointers:
                    if runtime.close_handle(opened_pointers[-1]) is False:
                        close_ok = False
                    opened_pointers.pop()
            if sync_peers and _is_process_group_available(group):
                # Ensure all peers closed remote handles before owners free backing memory.
                all_closed = _all_ranks_ok(close_ok, group, device)
        finally:
            if all_closed:
                with torch.musa.device(device):
                    while owned_pointers:
                        runtime.free(owned_pointers[-1])
                        owned_pointers.pop()
            elif owned_pointers:
                logger.error(
                    "Skipping musaFree for %d owned MUSA DiT %s IPC buffer(s) because peer handle close is unconfirmed",
                    len(owned_pointers),
                    role,
                )

    open_all_ok = False
    try:
        sig_alloc: tuple[int, bytes] | None = None
        buf_alloc: tuple[int, bytes] | None = None
        with torch.musa.device(device):
            sig_alloc = runtime.allocate_zeroed(signal_bytes)
            if sig_alloc is not None:
                owned_pointers.append(sig_alloc[0])
                buf_alloc = runtime.allocate_zeroed(staging_bytes)
                if buf_alloc is not None:
                    owned_pointers.append(buf_alloc[0])
            torch.musa.synchronize(device)

        alloc_ok = sig_alloc is not None and buf_alloc is not None
        if not _all_ranks_ok(alloc_ok, group, device):
            _rollback()
            logger.warning(
                "MUSA DiT %s IPC buffer allocation failed (staging_mb=%d); using MCCL",
                role,
                staging_bytes // (1024 * 1024),
            )
            return None

        assert sig_alloc is not None and buf_alloc is not None
        local_sig_ptr, local_sig_handle = sig_alloc
        local_buf_ptr, local_buf_handle = buf_alloc

        # 3) Exchange IPC handles over the existing process group and open remote peer handles.
        handles_exchanged = True
        all_handles = _all_gather_bytes(local_sig_handle + local_buf_handle, group, device)
        signal_ptrs: list[int] = [0] * world_size
        staging_ptrs: list[int] = [0] * world_size
        open_ok = True
        with torch.musa.device(device):
            for peer_rank, raw_handles in enumerate(all_handles):
                if peer_rank == rank:
                    signal_ptrs[peer_rank] = local_sig_ptr
                    staging_ptrs[peer_rank] = local_buf_ptr
                    continue
                if len(raw_handles) != 2 * _IPC_HANDLE_BYTES:
                    open_ok = False
                    break
                sig_ptr = runtime.open_handle(raw_handles[:_IPC_HANDLE_BYTES])
                if sig_ptr is None:
                    open_ok = False
                    break
                opened_pointers.append(sig_ptr)
                buf_ptr = runtime.open_handle(raw_handles[_IPC_HANDLE_BYTES:])
                if buf_ptr is None:
                    open_ok = False
                    break
                opened_pointers.append(buf_ptr)
                signal_ptrs[peer_rank] = sig_ptr
                staging_ptrs[peer_rank] = buf_ptr

        open_all_ok = _all_ranks_ok(open_ok, group, device)
    except BaseException:
        if not rolled_back:
            _rollback(allow_free_owned=not handles_exchanged)
        raise

    if not open_all_ok:
        _rollback(sync_peers=True)
        logger.warning("MUSA DiT %s IPC handle open failed; using MCCL", role)
        return None

    sync_mode = agreed_sync_mode if role == "sp" else 0
    logger.info(
        "MUSA DiT %s IPC enabled: group=%s rank=%d world_size=%d staging_mb=%d sync_mode=%d",
        role,
        group_name,
        rank,
        world_size,
        staging_bytes // (1024 * 1024),
        sync_mode,
    )
    return DitIpcWorkspace(
        role=role,
        device=device,
        rank=rank,
        world_size=world_size,
        staging_bytes=staging_bytes,
        peer_staging=_pad_rank_pointers(staging_ptrs),
        peer_signals=_pad_rank_pointers(signal_ptrs),
        direct_qkv_slot_bytes=direct_qkv_slot_bytes,
        direct_out_slot_bytes=direct_out_slot_bytes,
        cfg_slot_bytes=cfg_slot_bytes,
        sync_mode=sync_mode,
        runtime=runtime,
        owned_pointers=owned_pointers,
        opened_pointers=opened_pointers,
        cache_key=cache_key,
        group=group,
    )


def get_dit_ipc_workspace(
    group_name: str,
    device: torch.device,
    *,
    role: Literal["sp", "cfg"],
) -> DitIpcWorkspace | None:
    """Return a cached single-node MUSA MTLink IPC workspace for a DiT SP or CFG group.

    If any rank disables IPC via ``XLLM_DIT_DISABLE_*`` or cannot initialize ``libmusart.so`` /
    IPC ops, all ranks in ``group`` agree via collective reduction and fall back to MCCL.
    Returned workspaces are shared per ``(role, group_name, device)`` for the lifetime of the
    process group (worker lifetime in xLLM). Pipelines borrow the cached workspace without owning
    its teardown; only the process-group lifecycle manager (or a test fixture recreating groups
    in-process) should coordinate a single collective ``close()`` across all ranks after all
    users exit and before destroying the old group.
    """
    if device.type != "musa":
        return None
    if device.index is None:
        device = torch.device("musa", torch.musa.current_device())
    group = distributed.named_group(group_name, device)
    if group is None:
        return None
    world_size = group.size()
    if role == "sp" and world_size not in (2, 4, 8):
        return None
    if role == "cfg" and world_size != 2:
        return None

    key = (role, group_name, str(device))
    cached = _WORKSPACES.get(key)
    if cached is not None:
        cached_group, cached_ws = cached
        if cached_group is group and (cached_ws is None or not (cached_ws._closed or cached_ws._closing)):
            return cached_ws
        if cached_ws is not None and not (cached_ws._closed or cached_ws._closing):
            logger.warning(
                "Evicting unclosed MUSA DiT %s IPC workspace for group=%s device=%s after process-group change; "
                "call close() before recreating process groups to release IPC buffers",
                role,
                group_name,
                device,
            )
        _WORKSPACES.pop(key, None)

    workspace = _build_dit_ipc_workspace(role=role, group_name=group_name, group=group, device=device, cache_key=key)
    _WORKSPACES[key] = (group, workspace)
    return workspace
