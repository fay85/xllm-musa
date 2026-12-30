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

"""Node-local MUSA TP reduction with additive-gamma norm and optional FP8 output.

IPC handles are exchanged during initialization and after graph capture.
Eager projections write shared buffers directly; graphs read registered inputs.
Successful communicators are cached for the worker process lifetime.
"""

from __future__ import annotations

import ctypes
import socket
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Iterator

import torch
import torch.distributed as dist

from scripts.logger import logger

from .communication import register_tp_reducer, tp_all_reduce, tp_group

if TYPE_CHECKING:
    from xllm.python_v2.model_executor.runner import RunnerConfig

# Must match kMaxRanks in xllm/core/kernels/musa/all_reduce_common.cuh.
_MAX_TP_RANKS = 8
_MAX_TP4_GRAPH_REDUCE_BYTES = 8 * 1024 * 1024
_communicators: dict[tuple[str, dist.ProcessGroup], MusaAllReduceNorm] = {}


def tp_communicator_rows(config: RunnerConfig) -> int:
    return max(
        int(config.model_config.get("max_tokens_per_batch", 2048)),
        config.max_seqs_per_batch * config.query_width,
        *config.graph_capture_sizes,
    )


def tp_graph_rows(config: RunnerConfig) -> int:
    rows = max(config.graph_capture_sizes, default=config.max_seqs_per_batch * config.query_width)
    if config.model_config.get("is_draft_engine", False):
        rows *= int(config.model_config.get("num_draft_steps", 1)) + 1
    return rows


def _pad_rank_pointers(pointers: list[int]) -> list[int]:
    return pointers + [0] * (_MAX_TP_RANKS - len(pointers))


class _IpcHandle(ctypes.Structure):
    _fields_ = [("data", ctypes.c_byte * 64)]


class _MusaIpc:
    def __init__(self) -> None:
        self._runtime = ctypes.CDLL("libmusart.so")
        for name, arguments in (
            ("musaMalloc", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]),
            ("musaMemset", [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]),
            ("musaFree", [ctypes.c_void_p]),
            ("musaIpcGetMemHandle", [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]),
            ("musaIpcOpenMemHandle", [ctypes.POINTER(ctypes.c_void_p), _IpcHandle, ctypes.c_uint]),
            ("musaIpcCloseMemHandle", [ctypes.c_void_p]),
        ):
            function = getattr(self._runtime, name)
            function.argtypes = arguments
            function.restype = ctypes.c_int
        self._driver = ctypes.CDLL("libmusa.so")
        self._driver.muPointerGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ulonglong]
        self._driver.muPointerGetAttribute.restype = ctypes.c_int

    @staticmethod
    def _check(result: int) -> None:
        if result != 0:
            raise RuntimeError(f"MUSA IPC operation failed: {result}")

    def allocate(self, size: int) -> int:
        pointer = ctypes.c_void_p()
        self._check(self._runtime.musaMalloc(ctypes.byref(pointer), size))
        try:
            self._check(self._runtime.musaMemset(pointer, 0, size))
        except Exception:
            result = self._runtime.musaFree(pointer)
            if result != 0:
                logger.error("MUSA allocation rollback failed: %d", result)
            raise
        return int(pointer.value)

    def handle(self, pointer: int) -> bytes:
        handle = _IpcHandle()
        self._check(self._runtime.musaIpcGetMemHandle(ctypes.byref(handle), ctypes.c_void_p(pointer)))
        return bytes(handle)

    def allocation(self, pointer: int) -> tuple[bytes, int]:
        base = ctypes.c_void_p()
        # IPC exports the allocation base, not a graph-pool tensor's view.
        self._check(self._driver.muPointerGetAttribute(ctypes.byref(base), 11, pointer))
        return self.handle(int(base.value)), pointer - int(base.value)

    def open(self, handle: bytes) -> int:
        pointer = ctypes.c_void_p()
        self._check(self._runtime.musaIpcOpenMemHandle(ctypes.byref(pointer), _IpcHandle.from_buffer_copy(handle), 1))
        return int(pointer.value)

    def close(self, pointer: int) -> None:
        self._check(self._runtime.musaIpcCloseMemHandle(ctypes.c_void_p(pointer)))

    def free(self, pointer: int) -> None:
        self._check(self._runtime.musaFree(ctypes.c_void_p(pointer)))


class _MusaIpcCommunicator:
    def __init__(self, device: torch.device, group: dist.ProcessGroup, host_group: dist.ProcessGroup) -> None:
        self.device = device
        self.rank = group.rank()
        self.world_size = group.size()
        self._group = host_group
        self._ipc = _MusaIpc()
        self._owned: list[int] = []
        self._opened: dict[bytes, int] = {}

    def _exchange(self, value: Any) -> list[Any]:
        values = [None] * self.world_size
        # Object collectives allocate host tensors; keep inference-mode tensors
        # out of Gloo's in-place writes.
        with torch.inference_mode(False):
            dist.all_gather_object(values, value, group=self._group)
        return values

    def _peer_pointer(self, handle: bytes) -> int:
        pointer = self._opened.get(handle)
        if pointer is None:
            with torch.musa.device(self.device):
                pointer = self._ipc.open(handle)
            self._opened[handle] = pointer
        return pointer

    def _shared_buffer(self, size: int) -> torch.Tensor:
        pointer = self._ipc.allocate(size)
        self._owned.append(pointer)
        handles = self._exchange(self._ipc.handle(pointer))
        pointers = [pointer if rank == self.rank else self._peer_pointer(handle) for rank, handle in enumerate(handles)]
        return torch.tensor(_pad_rank_pointers(pointers), dtype=torch.int64)

    def _rollback_buffers(self) -> None:
        with torch.musa.device(self.device):
            for release, pointers in ((self._ipc.close, self._opened.values()), (self._ipc.free, self._owned)):
                for pointer in pointers:
                    try:
                        release(pointer)
                    except Exception:
                        logger.exception("MUSA IPC initialization rollback failed for pointer %d", pointer)
        self._opened.clear()
        self._owned.clear()


class MusaAllReduceNorm(_MusaIpcCommunicator):
    def __init__(
        self,
        device: torch.device,
        group: dist.ProcessGroup,
        host_group: dist.ProcessGroup,
        hidden: int,
        max_rows: int,
        *,
        eager_staging: bool = True,
    ) -> None:
        if max_rows <= 0:
            raise ValueError("MUSA TP normalization row capacity must be positive")
        super().__init__(device, group, host_group)
        self.hidden = hidden
        self.max_rows = max_rows
        try:
            # IPC allocations must bind the model device on embedded worker threads.
            with torch.musa.device(self.device):
                self._signals = self._shared_buffer(torch.ops.xllm_ops.tp_norm_signal_size())
                self._staging_slots: list[torch.Tensor] = []
                if eager_staging:
                    # Dual ping-pong staging buffers make skip_end_barrier=True race-free in eager
                    # mode: while peers may not have crossed the previous barrier yet, the next
                    # projection writes into the alternate slot before waiting at its start barrier.
                    self._staging_slots = [
                        self._shared_buffer(max_rows * hidden * 2),
                        self._shared_buffer(max_rows * hidden * 2),
                    ]
                self._staging_slot = 0
                # TP4 stores the complete FP32 reduction at the existing BF16 rounding boundary.
                partial_rows = max_rows if eager_staging else self.graph_reduce_rows
                shard_rows = (partial_rows + self.world_size - 1) // self.world_size
                self._partials = (
                    self._shared_buffer(shard_rows * hidden * 2)
                    if self.world_size == 4
                    else torch.zeros(_MAX_TP_RANKS, dtype=torch.int64)
                )
                self._input_buffers = [
                    torch.ops.xllm_ops.tp_norm_staging_view(slot, self.rank, max_rows, hidden, self.device)
                    for slot in self._staging_slots
                ]
                if self.world_size == 2:
                    self._argmax_signals = self._shared_buffer(torch.ops.xllm_ops.tp_norm_signal_size())
                    self._argmax_bufs = self._shared_buffer(4096)
                    self._gather_max_bytes = max(2 * 1024 * 1024, min(4 * 1024 * 1024, max_rows * hidden))
                    self._gather_signals = self._shared_buffer(torch.ops.xllm_ops.tp_norm_signal_size())
                    self._gather_bufs = self._shared_buffer(self._gather_max_bytes)
                else:
                    self._argmax_signals = None
                    self._argmax_bufs = None
                    self._gather_max_bytes = 0
                    self._gather_signals = None
                    self._gather_bufs = None
                if eager_staging:
                    self._scratch_max_rows = min(256, max_rows)
                    self._norm_q_scratch = (
                        torch.empty((self._scratch_max_rows, hidden), dtype=torch.float8_e4m3fn, device=self.device)
                        if hidden % 128 == 0
                        else None
                    )
                    self._norm_s_scratch = (
                        torch.empty((self._scratch_max_rows, hidden // 128), dtype=torch.float32, device=self.device)
                        if hidden % 128 == 0
                        else None
                    )
                    self._norm_bf16_scratch = torch.empty(
                        (self._scratch_max_rows, hidden), dtype=torch.bfloat16, device=self.device
                    )
                    self._residual_scratch = torch.empty(
                        (self._scratch_max_rows, hidden), dtype=torch.bfloat16, device=self.device
                    )
                else:
                    self._scratch_max_rows = 0
                    self._norm_q_scratch = None
                    self._norm_s_scratch = None
                    self._norm_bf16_scratch = None
                    self._residual_scratch = None
        except Exception:
            self._rollback_buffers()
            raise
        logger.info(
            "MUSA fused TP all-reduce/RMSNorm ready: rank=%d tp=%d hidden=%d max_rows=%d",
            self.rank,
            self.world_size,
            hidden,
            max_rows,
        )

    @property
    def _staging(self) -> torch.Tensor:
        return self._staging_slots[self._staging_slot]

    def reset_staging_slot(self) -> None:
        self._staging_slot = 0

    def _uses_ping_pong(self, x: torch.Tensor, slot: int) -> bool:
        return (
            self.world_size == 2
            and bool(self._input_buffers)
            and bool(self._staging_slots)
            and slot < len(self._input_buffers)
            and slot < len(self._staging_slots)
            and x.data_ptr() == int(self._input_buffers[slot].data_ptr())
        )

    def projection_output(self, rows: int) -> torch.Tensor | None:
        """Borrow the active ping-pong staging slot until the next fused reduction.

        TP2 keeps fixed IPC ping-pong buffers inside MUSA graphs; TP4 captured GEMMs
        keep their graph-pool outputs and registered addresses.
        The reduction's start barriers across ping-pong slots protect reuse.
        """
        if (
            not self._input_buffers
            or not 0 < rows <= self.max_rows
            or (self.world_size != 2 and is_graph_capture_active())
        ):
            return None
        if self.world_size == 2:
            registration = _graph_input_registration.get()
            if registration is not None and not registration.capturing:
                registration.track_ping_pong_warmup(self)
        return self._input_buffers[self._staging_slot][:rows]

    def can_fuse(self, x: torch.Tensor) -> bool:
        return (
            x.device == self.device
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and x.shape[1] == self.hidden
            and 0 < x.shape[0] <= self.max_rows
            and x.is_contiguous()
            and x.data_ptr() % 16 == 0
        )

    @property
    def graph_reduce_rows(self) -> int:
        if self.world_size == 4:
            return min(self.max_rows, _MAX_TP4_GRAPH_REDUCE_BYTES // (self.hidden * torch.bfloat16.itemsize))
        return self.max_rows

    def can_reduce_in_graph(self, x: torch.Tensor) -> bool:
        return _graph_input_registration.get() is not None and self.can_fuse(x) and x.shape[0] <= self.graph_reduce_rows

    def capture_reduce_inputs(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        registration = _graph_input_registration.get()
        if registration is None or not registration.capturing or not self.can_reduce_in_graph(value):
            return None
        return registration.record(self, value), self._partials, self._signals

    def _reduce_registered(self, value: torch.Tensor) -> torch.Tensor | None:
        inputs = self.capture_reduce_inputs(value)
        if inputs is None:
            return None
        return torch.ops.xllm_ops.tp_all_reduce(*inputs, value, self.rank, self.world_size)

    def _reduce_inplace(self, x: torch.Tensor) -> bool:
        registration = _graph_input_registration.get()
        if registration is None:
            return False
        if not registration.capturing:
            if self.can_reduce_in_graph(x):
                registration.record_warmup(self, x)
            return False
        output = self._reduce_registered(x)
        if output is None:
            return False
        # Peer reads finish before any rank overwrites its original input.
        if output.data_ptr() != x.data_ptr():
            x.copy_(output)
        return True

    def reduce(self, value: torch.Tensor) -> torch.Tensor:
        """Consume a local projection without copying a separate graph result back."""
        output = self._reduce_registered(value)
        if output is not None:
            return output
        tp_all_reduce(value)
        return value

    def _validate_inputs(self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> None:
        if not self._staging_slots or not self.can_fuse(x) or residual.shape != x.shape or not residual.is_contiguous():
            raise ValueError("MUSA fused TP normalization received unsupported inputs")
        if residual.dtype != x.dtype or residual.device != x.device or weight.shape != (self.hidden,):
            raise ValueError("MUSA fused TP normalization requires matching residual and weight")
        if weight.dtype != x.dtype or weight.device != x.device or not weight.is_contiguous():
            raise ValueError("MUSA fused TP normalization requires a contiguous BF16 weight on the same device")

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        skip_end_barrier: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_inputs(x, residual, weight)
        registration = _graph_input_registration.get()
        slot = self._staging_slot
        uses_ping_pong = self._uses_ping_pong(x, slot)
        if uses_ping_pong and registration is not None:
            if registration.capturing:
                registration.record_ping_pong_capture(self, skip_end_barrier=skip_end_barrier)
            else:
                registration.track_ping_pong_warmup(self)
        if uses_ping_pong or registration is None:
            rank_data = self._staging_slots[slot]
        else:
            rank_data = registration.record(self, x)
        staging_ptr = int(self._staging_slots[slot][self.rank]) if rank_data.device.type == "cpu" else 0
        output, residual_out, _ = torch.ops.xllm_ops.tp_all_reduce_gemma_rms_norm(
            rank_data,
            self._partials,
            self._signals,
            x,
            residual,
            weight,
            staging_ptr,
            self.rank,
            self.world_size,
            eps,
            False,
            skip_end_barrier,
        )
        if uses_ping_pong or registration is None or not registration.capturing:
            self._staging_slot = slot ^ 1
        return output, residual_out

    def forward_quantized(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        keep_hidden: bool = False,
        skip_end_barrier: bool = False,
        reuse_scratch: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Preserve BF16 norm rounding, then emit FP8 groups and optional normed BF16.

        When reuse_scratch=True and rows <= 256 (otherwise fresh buffers are allocated),
        outputs alias per-communicator scratch buffers and must be consumed before the
        next reuse_scratch=True call. In-place residual == residual_out aliasing on
        _residual_scratch is safe because the kernel reads each residual element before
        writing residual_out.
        """
        if self.hidden % 128:
            raise ValueError("MUSA fused FP8 normalization requires hidden divisible by 128")
        self._validate_inputs(x, residual, weight)
        registration = _graph_input_registration.get()
        slot = self._staging_slot
        uses_ping_pong = self._uses_ping_pong(x, slot)
        if uses_ping_pong and registration is not None:
            if registration.capturing:
                registration.record_ping_pong_capture(self, skip_end_barrier=skip_end_barrier)
            else:
                registration.track_ping_pong_warmup(self)
        if uses_ping_pong or registration is None:
            rank_data = self._staging_slots[slot]
        else:
            rank_data = registration.record(self, x)
        staging_ptr = int(self._staging_slots[slot][self.rank]) if rank_data.device.type == "cpu" else 0
        rows = x.shape[0]
        if reuse_scratch and self._norm_q_scratch is not None and rows <= self._scratch_max_rows:
            output_q = self._norm_q_scratch[:rows]
            output_s = self._norm_s_scratch[:rows]
            residual_out = self._residual_scratch[:rows]
            normed_bf16 = self._norm_bf16_scratch[:rows] if keep_hidden else None
        else:
            output_q = torch.empty((rows, self.hidden), dtype=torch.float8_e4m3fn, device=x.device)
            output_s = torch.empty((rows, self.hidden // 128), dtype=torch.float32, device=x.device)
            residual_out = torch.empty_like(x)
            normed_bf16 = torch.empty_like(x) if keep_hidden else None
        torch.ops.xllm_ops.tp_all_reduce_gemma_rms_norm_quant_out(
            rank_data,
            self._partials,
            self._signals,
            x,
            residual,
            residual_out,
            output_q,
            output_s,
            normed_bf16,
            weight,
            staging_ptr,
            self.rank,
            self.world_size,
            eps,
            skip_end_barrier,
        )
        if uses_ping_pong or registration is None or not registration.capturing:
            self._staging_slot = slot ^ 1
        return output_q, output_s, residual_out, normed_bf16

    def ipc_argmax_reduce(
        self, local_values: torch.Tensor, local_indices: torch.Tensor, id_offset: int
    ) -> torch.Tensor | None:
        argmax_bufs = getattr(self, "_argmax_bufs", None)
        argmax_signals = getattr(self, "_argmax_signals", None)
        if (
            self.world_size != 2
            or self.device.type != "musa"
            or argmax_bufs is None
            or argmax_signals is None
            or not hasattr(torch.ops.xllm_ops, "tp_ipc_argmax_reduce")
            or local_values.device != self.device
            or local_indices.device != self.device
            or local_values.dtype != torch.float32
            or local_indices.dtype != torch.int64
            or local_values.ndim != 1
            or local_indices.ndim != 1
            or local_values.shape != local_indices.shape
            or local_values.numel() == 0
            or local_values.numel() > 256
        ):
            return None
        local_values = local_values.contiguous()
        local_indices = local_indices.contiguous()
        global_indices = torch.empty_like(local_indices)
        torch.ops.xllm_ops.tp_ipc_argmax_reduce(
            argmax_bufs,
            argmax_signals,
            local_values,
            local_indices,
            global_indices,
            int(id_offset),
            self.rank,
            self.world_size,
        )
        return global_indices

    def ipc_all_gather_last_dim(self, value: torch.Tensor) -> torch.Tensor | None:
        gather_bufs = getattr(self, "_gather_bufs", None)
        gather_signals = getattr(self, "_gather_signals", None)
        gather_max_bytes = int(getattr(self, "_gather_max_bytes", 0))
        if (
            self.world_size != 2
            or self.device.type != "musa"
            or gather_bufs is None
            or gather_signals is None
            or gather_max_bytes <= 0
            or not hasattr(torch.ops.xllm_ops, "tp_ipc_all_gather_last_dim")
            or value.device != self.device
            or value.ndim != 2
            or value.shape[0] <= 0
            or value.shape[1] <= 0
        ):
            return None
        local_row_bytes = value.shape[1] * value.element_size()
        if local_row_bytes % 16 != 0 or local_row_bytes > gather_max_bytes:
            return None
        src = value.contiguous()
        if src.data_ptr() % 16 != 0:
            src = src.clone()
        if src.data_ptr() % 16 != 0:
            raise RuntimeError("MUSA IPC all-gather requires 16-byte aligned input")
        output = torch.empty((src.shape[0], src.shape[1] * 2), dtype=src.dtype, device=src.device)
        if output.data_ptr() % 16 != 0:
            raise RuntimeError("MUSA IPC all-gather requires 16-byte aligned output")
        torch.ops.xllm_ops.tp_ipc_all_gather_last_dim(
            gather_bufs,
            gather_signals,
            src,
            output,
            self.rank,
            self.world_size,
            gather_max_bytes,
        )
        return output

    def _can_ipc_embed_gather(self, input_ids: torch.Tensor, weight: torch.Tensor) -> bool:
        gather_bufs = getattr(self, "_gather_bufs", None)
        gather_signals = getattr(self, "_gather_signals", None)
        gather_max_bytes = int(getattr(self, "_gather_max_bytes", 0))
        if (
            self.world_size != 2
            or self.device.type != "musa"
            or gather_bufs is None
            or gather_signals is None
            or gather_max_bytes <= 0
            or input_ids.device != self.device
            or weight.device != self.device
            or input_ids.ndim != 1
            or input_ids.shape[0] <= 0
            or input_ids.dtype not in (torch.int32, torch.int64)
            or weight.ndim != 2
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
            or weight.data_ptr() % 16 != 0
            or weight.shape[1] * 2 != self.hidden
        ):
            return False
        local_row_bytes = weight.shape[1] * 2
        return local_row_bytes % 16 == 0 and local_row_bytes <= gather_max_bytes

    def ipc_embed_all_gather(self, input_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
        if not hasattr(torch.ops.xllm_ops, "tp_ipc_embed_all_gather") or not self._can_ipc_embed_gather(
            input_ids, weight
        ):
            return None
        ids = input_ids.contiguous()
        output = torch.empty((ids.shape[0], self.hidden), dtype=torch.bfloat16, device=self.device)
        torch.ops.xllm_ops.tp_ipc_embed_all_gather(
            self._gather_bufs,
            self._gather_signals,
            ids,
            weight,
            output,
            self.rank,
            self.world_size,
            int(self._gather_max_bytes),
        )
        return output

    def ipc_embed_all_gather_gemma_rmsnorm(
        self, input_ids: torch.Tensor, weight: torch.Tensor, norm_weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if (
            not hasattr(torch.ops.xllm_ops, "tp_ipc_embed_all_gather_gemma_rmsnorm")
            or not self._can_ipc_embed_gather(input_ids, weight)
            or norm_weight.device != self.device
            or norm_weight.dtype != torch.bfloat16
            or not norm_weight.is_contiguous()
            or norm_weight.numel() != self.hidden
            or norm_weight.data_ptr() % 16 != 0
            or self.hidden // 8 > 1024
        ):
            return None
        ids = input_ids.contiguous()
        normed = torch.empty((ids.shape[0], self.hidden), dtype=torch.bfloat16, device=self.device)
        residual = torch.empty((ids.shape[0], self.hidden), dtype=torch.bfloat16, device=self.device)
        torch.ops.xllm_ops.tp_ipc_embed_all_gather_gemma_rmsnorm(
            self._gather_bufs,
            self._gather_signals,
            ids,
            weight,
            norm_weight,
            float(eps),
            normed,
            residual,
            self.rank,
            self.world_size,
            int(self._gather_max_bytes),
        )
        return normed, residual

    def ipc_embed_all_gather_dual_gemma_rmsnorm_concat(
        self,
        input_ids: torch.Tensor,
        weight: torch.Tensor,
        carried_hidden: torch.Tensor,
        emb_norm_weight: torch.Tensor,
        hid_norm_weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor | None:
        if (
            not hasattr(torch.ops.xllm_ops, "tp_ipc_embed_all_gather_dual_gemma_rmsnorm_concat")
            or not self._can_ipc_embed_gather(input_ids, weight)
            or carried_hidden.device != self.device
            or carried_hidden.dtype != torch.bfloat16
            or carried_hidden.ndim != 2
            or carried_hidden.shape != (input_ids.shape[0], self.hidden)
            or not carried_hidden.is_contiguous()
            or carried_hidden.data_ptr() % 16 != 0
            or emb_norm_weight.device != self.device
            or emb_norm_weight.dtype != torch.bfloat16
            or not emb_norm_weight.is_contiguous()
            or emb_norm_weight.numel() != self.hidden
            or emb_norm_weight.data_ptr() % 16 != 0
            or hid_norm_weight.device != self.device
            or hid_norm_weight.dtype != torch.bfloat16
            or not hid_norm_weight.is_contiguous()
            or hid_norm_weight.numel() != self.hidden
            or hid_norm_weight.data_ptr() % 16 != 0
            or self.hidden // 8 > 1024
        ):
            return None
        ids = input_ids.contiguous()
        output = torch.empty((ids.shape[0], self.hidden * 2), dtype=torch.bfloat16, device=self.device)
        torch.ops.xllm_ops.tp_ipc_embed_all_gather_dual_gemma_rmsnorm_concat(
            self._gather_bufs,
            self._gather_signals,
            ids,
            weight,
            carried_hidden,
            emb_norm_weight,
            hid_norm_weight,
            float(eps),
            output,
            self.rank,
            self.world_size,
            int(self._gather_max_bytes),
        )
        return output


class _GraphInputRegistration:
    """Bind per-call pointer tables after capture, before its first replay.

    Input references survive only through registration. The graph owns the
    pool allocations; retaining intermediate tensors afterwards would prevent
    serial target/draft graphs from sharing those allocations.
    """

    def __init__(self) -> None:
        self._shapes: dict[MusaAllReduceNorm, list[tuple[int, ...]]] = {}
        self._rank_data: dict[MusaAllReduceNorm, torch.Tensor] = {}
        self._inputs: dict[MusaAllReduceNorm, list[torch.Tensor]] = {}
        self._ping_pong_initial_slot: dict[MusaAllReduceNorm, int] = {}
        self._ping_pong_capture_count: dict[MusaAllReduceNorm, int] = {}
        self._ping_pong_capture_last_skipped: dict[MusaAllReduceNorm, bool] = {}
        self._capturing = False

    @property
    def capturing(self) -> bool:
        return self._capturing

    def track_ping_pong_warmup(self, communicator: MusaAllReduceNorm) -> None:
        self._ping_pong_initial_slot.setdefault(communicator, communicator._staging_slot)

    def record_ping_pong_capture(self, communicator: MusaAllReduceNorm, *, skip_end_barrier: bool) -> None:
        self._ping_pong_capture_count[communicator] = self._ping_pong_capture_count.get(communicator, 0) + 1
        self._ping_pong_capture_last_skipped[communicator] = skip_end_barrier

    def record_warmup(self, communicator: MusaAllReduceNorm, x: torch.Tensor) -> None:
        self._shapes.setdefault(communicator, []).append(tuple(x.shape))

    def record(self, communicator: MusaAllReduceNorm, x: torch.Tensor) -> torch.Tensor:
        if not self._capturing:
            self.record_warmup(communicator, x)
            return communicator._staging
        inputs = self._inputs.setdefault(communicator, [])
        shapes = self._shapes.get(communicator, ())
        if len(inputs) >= len(shapes) or shapes[len(inputs)] != tuple(x.shape):
            raise RuntimeError("MUSA graph TP normalization differs from its warmup")
        pointers = self._rank_data[communicator][len(inputs)]
        inputs.append(x)
        return pointers

    @contextmanager
    def capture(self) -> Iterator[None]:
        if _graph_input_registration.get() is not None or self._rank_data:
            raise RuntimeError("MUSA TP normalization registration requires a fresh capture context")
        for communicator, initial_slot in self._ping_pong_initial_slot.items():
            communicator._staging_slot = initial_slot
        self._ping_pong_capture_count.clear()
        self._ping_pong_capture_last_skipped.clear()
        # Keep pointer tables outside the shared graph pool. Allocating them
        # inside a GEMM/MCCL graph produces invalid addresses on MUSA replay.
        self._rank_data = {
            communicator: torch.empty((len(shapes), _MAX_TP_RANKS), dtype=torch.int64, device=communicator.device)
            for communicator, shapes in self._shapes.items()
        }
        self._capturing = True
        token = _graph_input_registration.set(self)
        try:
            yield
        except BaseException:
            raise
        else:
            for communicator, count in self._ping_pong_capture_count.items():
                if count % 2 == 1 and self._ping_pong_capture_last_skipped.get(communicator, False):
                    raise RuntimeError(
                        "MUSA graph TP2 ping-pong capture with an odd call count "
                        "requires skip_end_barrier=False on the final call"
                    )
        finally:
            _graph_input_registration.reset(token)
            self._capturing = False

    def clear_inputs(self) -> None:
        self._inputs.clear()

    def all_ranks_ok(self, local_ok: bool) -> bool:
        """Vote outside graph capture, visiting communicators in the same order on every TP rank."""
        # TP2 can use only the preallocated ping-pong slots, without recording
        # any pointer-table shapes. Every touched communicator must vote once.
        agreed = local_ok
        for communicator in dict.fromkeys((*self._shapes, *self._ping_pong_initial_slot)):
            peers = communicator._exchange(local_ok)
            agreed = agreed and all(peers)
        return agreed

    def bind(self) -> tuple[torch.Tensor, ...]:
        for communicator, shapes in self._shapes.items():
            inputs = self._inputs.get(communicator, [])
            if len(inputs) != len(shapes):
                raise RuntimeError("MUSA graph TP normalization call count differs from its warmup")
            with torch.musa.device(communicator.device):
                local = [(tuple(x.shape), x.data_ptr(), *communicator._ipc.allocation(x.data_ptr())) for x in inputs]
                peers = communicator._exchange(local)
                if any(len(entries) != len(local) for entries in peers):
                    raise RuntimeError("MUSA graph TP normalization call counts differ across ranks")
                rank_data = []
                for index, x in enumerate(inputs):
                    records = [entries[index] for entries in peers]
                    if any(shape != tuple(x.shape) for shape, *_ in records):
                        raise RuntimeError("MUSA graph TP normalization call order differs across ranks")
                    pointers = [
                        pointer if rank == communicator.rank else communicator._peer_pointer(handle) + offset
                        for rank, (_, pointer, handle, offset) in enumerate(records)
                    ]
                    rank_data.append(_pad_rank_pointers(pointers))
                self._rank_data[communicator].copy_(torch.tensor(rank_data, dtype=torch.int64))
                torch.musa.current_stream(communicator.device).synchronize()
        self._inputs.clear()
        return tuple(self._rank_data.values())


_graph_input_registration: ContextVar[_GraphInputRegistration | None] = ContextVar(
    "musa_graph_input_registration", default=None
)


def is_graph_registration_active() -> bool:
    return _graph_input_registration.get() is not None


def is_graph_capture_active() -> bool:
    registration = _graph_input_registration.get()
    return registration is not None and registration._capturing


@contextmanager
def prepare_tp_norm_inputs() -> Iterator[_GraphInputRegistration]:
    """Count one real eager warmup so graph pointer tables have exact sizes."""
    if _graph_input_registration.get() is not None:
        raise RuntimeError("MUSA TP normalization graph registration cannot be nested")
    registration = _GraphInputRegistration()
    token = _graph_input_registration.set(registration)
    try:
        yield registration
    finally:
        _graph_input_registration.reset(token)


def get_tp_all_reduce_norm(
    device: torch.device, hidden: int, tp_size: int, max_rows: int, *, eager_staging: bool = True
) -> MusaAllReduceNorm | None:
    if device.type != "musa" or tp_size not in (2, 4) or not 0 < hidden <= 8192 or hidden % 8:
        return None
    if max_rows <= 0:
        raise ValueError("MUSA TP normalization row capacity must be positive")
    if device.index is None:
        device = torch.device("musa", torch.musa.current_device())
    group = tp_group(device)
    if group.size() != tp_size:
        raise ValueError("MUSA TP normalization group does not match the model")
    key = (str(device), group)
    if key not in _communicators:
        host_group = dist.new_group(
            ranks=dist.get_process_group_ranks(group), backend="gloo", use_local_synchronization=True
        )
        try:
            hosts = [None] * tp_size
            with torch.inference_mode(False):
                dist.all_gather_object(hosts, socket.gethostname(), group=host_group)
            communicator = (
                MusaAllReduceNorm(device, group, host_group, hidden, max_rows, eager_staging=eager_staging)
                if len(set(hosts)) == 1
                else None
            )
        except Exception:
            try:
                dist.destroy_process_group(host_group)
            except Exception:
                logger.exception("MUSA TP normalization host group rollback failed")
            raise
        if communicator is None:
            dist.destroy_process_group(host_group)
            return None
        _communicators[key] = communicator
    communicator = _communicators[key]
    if communicator.hidden != hidden or communicator.max_rows < max_rows:
        return None
    if eager_staging and not communicator._staging_slots:
        return None
    register_tp_reducer(device, group, communicator._reduce_inplace)
    return communicator
