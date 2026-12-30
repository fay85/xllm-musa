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

"""MoE routing and EP-local W4A8/BF16 expert execution for DeepSeek-V4.1 on MUSA."""

from __future__ import annotations

import inspect
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from scripts.logger import logger
from xllm.python_v2.platforms.musa.deepseek_v41_verify_replay import (
    fused_w4a8_combine_ar_mhc,
    fused_w4a8_combine_ar_mhc_max_rows,
    reduce_moe_ep,
)
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import Dsv41PrefillShard
from xllm.python_v2.platforms.musa.models.base import lookup_state_tensor
from xllm.python_v2.platforms.musa.models.deepseek_v41_attention import dequantize_attention_weight
from xllm.python_v2.platforms.musa.models.deepseek_v41_config import (
    BLOCK_SCALE,
    MAX_FUSED_MHC_ROWS,
    DeepseekV41Config,
    default_sqmma_max_m,
    parse_bool_env,
    parse_positive_int_env,
)
from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict

W4A8_WEIGHT_GROUP = 128
FP4_WEIGHT_GROUP = 32
DEFAULT_FP4_DOWN_INPUT_SCALE = 0.25
W4A8_PADDED_MAX_ROWS = 512
W4A8_RAGGED_MAX_ROWS = 16384
_W4A8_BUILTIN_RAGGED_MAX_ROWS = 3072
_SHARED_OVERLAP_STREAMS: dict[int | None, tuple[object, object, object]] = {}
_LOGGED_OVERLAP_MARKERS: set[str] = set()
_PREFILL_ALLOC_WARMUP_DONE: bool = False
_IPC_FP8_GATE_AG_MAX_BYTES = 4 * 1024 * 1024
_FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def factor_fp4_scales_2d(raw_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Lossless MXFP4 UE8M0 scale factorization matching C++ checkpoint loader.

    Given raw UE8M0 scale bytes [N, G] (real scale = 2^(e - 127)):
      epilogue[n]    = 2^(row_max[n] - 133) (FP32)
      residual[n, g] = e[n, g] - row_max[n] + 133 (UE8M0 uint8 in [119..133])
    Exact identity: 2^(e - 127) == epilogue[n] * 2^(residual[n, g] - 127).
    """
    if raw_scale.ndim != 2 or raw_scale.element_size() != 1:
        raise ValueError(
            f"FP4 UE8M0 scale must be a 2D 1-byte tensor, got shape={tuple(raw_scale.shape)} dtype={raw_scale.dtype}"
        )
    u8 = raw_scale.contiguous().view(torch.uint8)
    if u8.numel() == 0:
        return (
            torch.empty(u8.shape, dtype=torch.uint8, device=u8.device),
            torch.empty((u8.size(0),), dtype=torch.float32, device=u8.device),
        )
    if bool(((u8 == 0) | (u8 == 255)).any()):
        raise ValueError("Invalid UE8M0 FP4 scale byte (0 or 255)")
    u8_i32 = u8.to(torch.int32)
    row_max = u8_i32.amax(dim=1)
    row_min = u8_i32.amin(dim=1)
    max_span = int((row_max - row_min).max().item())
    if max_span > 14:
        raise ValueError(f"FP4 row scale exponent span exceeds lossless [-8,+6] window: {max_span}")
    epilogue = torch.ldexp(torch.ones(u8.size(0), dtype=torch.float32, device=u8.device), row_max - 133)
    residual = (u8_i32 + (133 - row_max).unsqueeze(1)).to(torch.uint8).contiguous()
    return residual, epilogue.contiguous()


def dequant_mxfp4_weight(
    packed_i8: torch.Tensor,
    scale_res: torch.Tensor,
    scale_epi: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reference dequantizer for packed E2M1 nibbles + factored UE8M0 scales."""
    u8 = packed_i8.contiguous().view(torch.uint8)
    lo = (u8 & 0x0F).to(torch.long)
    hi = ((u8 >> 4) & 0x0F).to(torch.long)
    lut = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=u8.device)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(*u8.shape[:-1], u8.shape[-1] * 2)
    res_f32 = torch.ldexp(
        torch.ones(scale_res.shape, dtype=torch.float32, device=u8.device),
        scale_res.to(torch.int32) - 127,
    )
    full_scale = res_f32 * scale_epi.to(torch.float32).unsqueeze(-1)
    grouped = vals.reshape(*vals.shape[:-1], scale_res.shape[-1], FP4_WEIGHT_GROUP)
    out = (grouped * full_scale.unsqueeze(-1)).reshape(vals.shape)
    return out.to(dtype)


def _parse_expert_format_env() -> str:
    raw = os.environ.get("XLLM_DSV41_EXPERT_FORMAT", "").strip().lower()
    if raw in ("", "auto"):
        return "auto"
    if raw in ("native_fp4", "native_fp4_mate", "fp4"):
        return "native_fp4"
    if raw in ("w4afp8_mt", "w4afp8", "w4a8"):
        return "w4afp8_mt"
    raise ValueError(f"Unsupported XLLM_DSV41_EXPERT_FORMAT={raw!r}; expected auto, w4afp8_mt, or native_fp4")


def _allgather_packed_fp8_gate(packed_u8: torch.Tensor, world_size: int, total_rows: int) -> torch.Tensor:
    """Gather packed FP8+gate rows via 1-barrier IPC within 4 MiB, else MCCL."""
    gathered_buf = None
    ipc_gathered = distributed.try_ipc_allgather(
        packed_u8, world_size=world_size, max_bytes=_IPC_FP8_GATE_AG_MAX_BYTES
    )
    if ipc_gathered is not None:
        gathered_buf = ipc_gathered.reshape(world_size * packed_u8.size(0), packed_u8.size(1))
        if "MK_PF_FUSE_IPC_AG" not in _LOGGED_OVERLAP_MARKERS:
            _LOGGED_OVERLAP_MARKERS.add("MK_PF_FUSE_IPC_AG")
            logger.info(
                f"V41_PY_MK_PF_FUSE_IPC_AG_ACTIVE rows={total_rows} per_rank_bytes={packed_u8.nbytes}"
            )
    if gathered_buf is None:
        group = distributed.tp_group(packed_u8.device)
        gathered_buf = packed_u8.new_empty((world_size * packed_u8.size(0), packed_u8.size(1)))
        torch.distributed.all_gather_into_tensor(gathered_buf, packed_u8, group=group)
    return gathered_buf[:total_rows].contiguous()


def _prewarm_prefill_allocator(device: torch.device) -> None:
    """Pre-reserve caching-allocator slabs on first wide prefill to prevent mid-run musaMalloc stalls."""
    target_mb = 2816
    mem_info_fn = getattr(torch.musa, "mem_get_info", None)
    if mem_info_fn is not None:
        free_bytes, _ = mem_info_fn(device)
        safe_mb = max(0, int(free_bytes // (1024 * 1024)) - 4096)
        target_mb = min(target_mb, safe_mb)
    if target_mb < 64:
        return
    slabs: list[torch.Tensor] = []
    remaining = target_mb
    for chunk_mb in (512, 512, 512, 512, 256, 256, 128, 128):
        if remaining < chunk_mb:
            continue
        slabs.append(torch.empty((chunk_mb * 1024 * 1024,), dtype=torch.uint8, device=device))
        remaining -= chunk_mb
    del slabs


def _try_custom_ar_bf16(value: torch.Tensor) -> torch.Tensor | None:
    if value.device.type != "musa" or value.dtype != torch.bfloat16:
        return None
    custom_ar = getattr(sys.modules.get("xllm_runtime"), "dsv41_allreduce_tp", None)
    if custom_ar is None:
        return None
    return custom_ar(value)


_MUSA_STREAM_HAS_PRIORITY: bool | None = None
_MUSA_EVENT_HAS_DEVICE: bool | None = None


def _xllm_op_available(name: str) -> bool:
    return hasattr(torch.ops, "xllm_ops") and hasattr(torch.ops.xllm_ops, name)


def _new_musa_side_stream(device: torch.device) -> object:
    global _MUSA_STREAM_HAS_PRIORITY
    if _MUSA_STREAM_HAS_PRIORITY is None:
        _MUSA_STREAM_HAS_PRIORITY = "priority" in inspect.signature(torch.musa.Stream).parameters
    with torch.musa.device(device):
        if _MUSA_STREAM_HAS_PRIORITY:
            return torch.musa.Stream(device=device, priority=-1)
        return torch.musa.Stream(device=device)


def _new_musa_event(device: torch.device) -> object:
    global _MUSA_EVENT_HAS_DEVICE
    if _MUSA_EVENT_HAS_DEVICE is None:
        _MUSA_EVENT_HAS_DEVICE = "device" in inspect.signature(torch.musa.Event).parameters
    with torch.musa.device(device):
        if _MUSA_EVENT_HAS_DEVICE:
            return torch.musa.Event(device=device)
        return torch.musa.Event()


def _shared_overlap_context(device: torch.device) -> tuple[object, object, object]:
    key = device.index
    entry = _SHARED_OVERLAP_STREAMS.get(key)
    if entry is None:
        side = _new_musa_side_stream(device)
        entry = (side, _new_musa_event(device), _new_musa_event(device))
        _SHARED_OVERLAP_STREAMS[key] = entry
    return entry



class DeepseekV41MoE(nn.Module):
    """Python routing and EP-local expert ownership for the W4AFP8 MT checkpoint."""

    _w9p_blk8: bool = False
    _w9z_decode_ragged: bool = False
    _w9z_decode_min_m: int = 1
    _w9z_decode_max_m: int = 256
    _mk_draft_w9z_ragged: bool = True
    _w9w_zero_sync_prefill: bool = False
    _w9w_zero_sync_prefill_max_rows: int = 3072
    _fuse_fp8_gate_ag: bool = False
    _mk_pf_fp8_dense: bool = False
    _decode_fp8_shared: bool = False
    _decode_fp8_shared_min_m: int = 61
    _fused_w4a8_ar_mhc: bool = False
    _fused_w4a8_ar_max_m: int = 0
    _shared_overlap: bool = False
    _ragged_min_rows: int = W4A8_PADDED_MAX_ROWS + 1
    _w6k_nonpart_bf16: bool = False
    _w6k_nonpart_max_rows: int = 1536
    _prefill_fp8_ep_gather: bool = False
    _overlap_input_ag_gate: bool = False
    _prefill_shared_rs_overlap: bool = False
    _custom_ar_bf16: bool = False
    _common_gather_scale: bool | None = None
    _is_native_fp4: bool = False
    _fp4_blk8: bool = False
    _fp4_down_input_scale: float = DEFAULT_FP4_DOWN_INPUT_SCALE
    _fp4_gu_so: str = ""
    _fp4_dn_so: str = ""
    _fp4_m32_so: str = ""
    _fp4_mate_dir: str = ""
    _fp4_prefill_fp8_ag: bool = True
    _fp4_fuse_gate_ag: bool = True
    _fp4_fuse_min_rows: int = 128
    _fp4_fuse_max_rows: int = 16384
    _fp4_compact_max_rows: int = 8192
    _fp4_tail_compact: bool = True
    _eplb_state: Any = None
    _eplb_profile: bool = False

    def __init__(
        self,
        cfg: DeepseekV41Config,
        layer_id: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        strided_experts: bool = False,
        eager_shared_bf16: bool = False,
    ) -> None:
        super().__init__()
        if cfg.ep_size <= 0 or not 0 <= cfg.ep_rank < cfg.ep_size or cfg.n_routed_experts % cfg.ep_size:
            raise ValueError(f"invalid expert partition for DSV4.1 EP rank {cfg.ep_rank}/{cfg.ep_size}")
        if cfg.ep_size > 1 and (cfg.dp_size != 1 or cfg.ep_size != cfg.tp_size):
            raise NotImplementedError("DSV4.1 EP needs replicated token rows across the EP group")
        self.cfg = cfg
        self.layer_id = layer_id
        self.dtype = dtype
        self.device = device
        self.experts_per_rank = cfg.n_routed_experts // cfg.ep_size
        self.first_expert = self.experts_per_rank * cfg.ep_rank
        self.experts_per_token = cfg.n_activated_experts
        self.swiglu_limit = cfg.swiglu_limit
        self._strided_experts = strided_experts and cfg.ep_size == 8
        self._prefill_bf16_reduce = (
            self._strided_experts
            and layer_id <= max(cfg.kv_source_layer_ids, default=-1)
        )
        self._ragged_provider = os.environ.get("XLLM_DSV41_PREFILL_RAGGED_S4FP8_DIR", "")
        self._ragged_min_rows = 128
        self._w6k_nonpart_bf16 = device.type == "musa" and cfg.ep_size == 8
        self._w6k_nonpart_max_rows = 1536
        self._prefill_fp8_ep_gather = device.type == "musa" and cfg.ep_size == 8
        self._fuse_fp8_gate_ag = device.type == "musa" and cfg.ep_size == 8
        self._overlap_input_ag_gate = device.type == "musa" and cfg.ep_size == 8
        self._prefill_shared_rs_overlap = device.type == "musa" and parse_bool_env(
            "XLLM_DSV41_PREFILL_SHARED_RS_OVERLAP", True
        )
        self._custom_ar_bf16 = device.type == "musa"
        self._prefill_alloc_warmup = device.type == "musa"
        self._common_gather_scale: bool | None = None
        self._gate_up_input_scale = 0.0
        self._down_input_scale = 0.0
        self._is_native_fp4 = False
        self._fp4_blk8 = False
        self._fp4_down_input_scale = float(
            os.environ.get("XLLM_DSV41_FP4_V2_DOWN_INPUT_SCALE", str(DEFAULT_FP4_DOWN_INPUT_SCALE))
        )
        self._fp4_gu_so = os.environ.get("XLLM_DSV41_FP4_V2_GU_SO", "").strip()
        self._fp4_dn_so = os.environ.get("XLLM_DSV41_FP4_V2_DN_SO", "").strip()
        self._fp4_m32_so = os.environ.get("XLLM_DSV41_FP4_M32_SO", "").strip()
        self._fp4_mate_dir = ""
        self._fp4_prefill_fp8_ag = parse_bool_env("XLLM_DSV41_FP4_PREFILL_FP8_AG", True)
        self._fp4_fuse_gate_ag = parse_bool_env("XLLM_DSV41_FP4_PREFILL_FUSE_GATE_AG", True)
        self._fp4_fuse_min_rows = parse_positive_int_env("XLLM_DSV41_FP4_PREFILL_FUSE_GATE_AG_MIN_ROWS", 128)
        self._fp4_fuse_max_rows = parse_positive_int_env("XLLM_DSV41_FP4_PREFILL_FUSE_GATE_AG_MAX_ROWS", 16384)
        self._fp4_compact_max_rows = parse_positive_int_env("XLLM_DSV41_FP4_COMPACT_PREFILL_MAX_ROWS", 8192)
        self.register_buffer("expert_gate_up_res", None, persistent=False)
        self.register_buffer("expert_gate_up_epi", None, persistent=False)
        self.register_buffer("expert_down_res", None, persistent=False)
        self.register_buffer("expert_down_epi", None, persistent=False)
        self._w9p_blk8 = False
        self._w9z_decode_ragged = device.type == "musa"
        self._w9z_decode_min_m = 1
        # Keep target decode on the ragged W4A8 path through b=32 (192 rows).
        # Note: w4a8.cu kMaxRoutes=1024 caps decode_ragged_prep_atomic_kernel at
        # rows=170 for topk=6 (b=28); b=29..32 take chunked prep inside w9z.
        self._w9z_decode_max_m = 256
        self._mk_draft_w9z_ragged = True
        self._w9w_zero_sync_prefill = device.type == "musa"
        self._w9w_zero_sync_prefill_max_rows = 3072
        self._fused_w4a8_ar_mhc = device.type == "musa" and cfg.ep_size == 8 and cfg.tp_size == 8
        self._fused_w4a8_ar_max_m = MAX_FUSED_MHC_ROWS
        self._eplb_state = None
        self._eplb_profile = False
        self._has_prewarm_zero_ids = _xllm_op_available("deepseek_v41_w4a8_prewarm_zero_ids")
        self._has_pack_fp8_gate_u8 = _xllm_op_available("deepseek_v41_prefill_pack_fp8_gate_u8")
        self._has_unpack_fp8_gate_u8 = _xllm_op_available("deepseek_v41_prefill_unpack_fp8_gate_u8")
        self._has_ragged_meta_begin = _xllm_op_available("deepseek_v41_prefill_ragged_metadata_begin")
        self._has_ragged_meta_finish = _xllm_op_available("deepseek_v41_prefill_ragged_metadata_finish")
        self._has_ragged_experts_prepared = _xllm_op_available("deepseek_v41_prefill_ragged_experts_prepared")
        self._has_rowwise_fp8_pad16 = _xllm_op_available("deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
        self._has_swiglu_rowwise_fp8_pad16 = _xllm_op_available("deepseek_v41_mk_swiglu_rowwise_fp8_pad16")
        intermediate = cfg.moe_intermediate_size
        hidden = cfg.hidden_size
        eplb_extra = 0
        if device.type == "musa" and cfg.ep_size == 8 and cfg.n_routed_experts == 384:
            from xllm.python_v2.platforms.musa.models.deepseek_v41_eplb import eplb_prealloc_extra_slots

            eplb_extra = eplb_prealloc_extra_slots(
                ep_size=cfg.ep_size,
                n_routed_experts=cfg.n_routed_experts,
                experts_per_rank=self.experts_per_rank,
                layer_id=layer_id,
                device=device,
            )
        alloc_experts = self.experts_per_rank + eplb_extra
        # MT packs two signed INT4 values per byte. Ordinary FP32 checkpoint
        # scales are cast to BF16, with one value per 128 original K channels.
        for name, rows, columns in (("gate_up", 2 * intermediate, hidden), ("down", hidden, intermediate)):
            self.register_parameter(
                f"expert_{name}",
                nn.Parameter(
                    torch.empty(alloc_experts, rows, columns // 2, dtype=torch.int8, device=device),
                    requires_grad=False,
                ),
            )
            self.register_parameter(
                f"expert_{name}_scale",
                nn.Parameter(
                    torch.empty(
                        self.experts_per_rank, rows, columns // W4A8_WEIGHT_GROUP, dtype=torch.bfloat16, device=device
                    ),
                    requires_grad=False,
                ),
            )
        self.gate = nn.Parameter(
            torch.empty(cfg.n_routed_experts, hidden, dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.gate_bias = nn.Parameter(
            torch.empty(cfg.n_routed_experts, dtype=torch.float32, device=device), requires_grad=False
        )
        self.register_parameter("gate_bias_vl", None)
        self._eager_shared_bf16 = eager_shared_bf16
        self._shared_max_rows = 0
        if (
            eager_shared_bf16
            and cfg.ep_size == 8
            and intermediate % 256 == 0
            and hidden % 32 == 0
            and device.type == "musa"
            and torch.musa.get_device_capability(device) == (3, 1)
        ):
            self._shared_max_rows = 408
        self._shared_overlap = self._shared_max_rows > 0
        self.register_buffer("_shared_w13_local", None, persistent=False)
        self.register_buffer("_shared_w2_local", None, persistent=False)
        self.register_buffer("_shared_w13_tp8_fp8_t", None, persistent=False)
        self.register_buffer("_shared_w13_tp8_col_scale", None, persistent=False)
        self.register_buffer("_shared_w2_tp8_fp8_t", None, persistent=False)
        self.register_buffer("_shared_w2_tp8_col_scale", None, persistent=False)
        self._decode_fp8_shared = (
            parse_bool_env("XLLM_DSV41_DECODE_FP8_SHARED", True)
            and device.type == "musa"
            and eager_shared_bf16
            and self._shared_max_rows > 0
            and (intermediate // cfg.ep_size) % 16 == 0
            and hidden % 16 == 0
        )
        self._decode_fp8_shared_min_m = parse_positive_int_env(
            "XLLM_DSV41_DECODE_FP8_SHARED_MIN_M", default_sqmma_max_m(device) + 1
        )
        self.register_buffer("_shared_gu_fp8_t", None, persistent=False)
        self.register_buffer("_shared_gu_col_scale", None, persistent=False)
        self.register_buffer("_shared_dn_fp8_t", None, persistent=False)
        self.register_buffer("_shared_dn_col_scale", None, persistent=False)
        self._mk_pf_fp8_dense = (
            device.type == "musa"
            and eager_shared_bf16
            and self._shared_max_rows > 0
            and intermediate % 16 == 0
            and hidden % 16 == 0
        )
        shared_dtype = torch.bfloat16 if eager_shared_bf16 else torch.float8_e4m3fn
        for name, rows, columns in (
            ("w1", intermediate, hidden),
            ("w3", intermediate, hidden),
            ("w2", hidden, intermediate),
        ):
            self.register_parameter(
                f"shared_{name}",
                nn.Parameter(torch.empty(rows, columns, dtype=shared_dtype, device=device), requires_grad=False),
            )
            if eager_shared_bf16:
                continue
            self.register_parameter(
                f"shared_{name}_scale",
                nn.Parameter(
                    torch.empty(rows // BLOCK_SCALE, columns // BLOCK_SCALE, dtype=torch.float32, device=device),
                    requires_grad=False,
                ),
            )

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        *,
        prefix: str | None = None,
    ) -> tuple[int, list[str]]:
        """Load only this EP rank's expert tensors and a full shared expert."""
        prefix = f"layers.{self.layer_id}." if prefix is None else prefix
        loaded = 0
        missing: list[str] = []
        # Use the same rank-major IDs as the native kernel with the matching
        # strided checkpoint layout. The same permutation applies to every gate
        # row, including modality bias, before deterministic route selection.
        permutation = None
        if self._strided_experts:
            permutation = torch.arange(self.cfg.n_routed_experts).view(-1, self.cfg.ep_size).t().reshape(-1)
        self._gate_up_input_scale = 0.0
        self._down_input_scale = 0.0
        self._is_native_fp4 = False
        self._fp4_blk8 = False
        self._w9p_blk8 = False
        self._eplb_state = None
        self._eplb_profile = False
        self._common_gather_scale = None
        probe_expert = self.cfg.ep_rank if self._strided_experts else self.first_expert
        probe_name = f"{prefix}ffn.experts.{probe_expert}.w1"
        has_w4a8_scale = lookup_state_tensor(state_dicts, f"{probe_name}.weight_scale_inv") is not None
        has_fp4_scale = lookup_state_tensor(state_dicts, f"{probe_name}.scale") is not None
        requested_format = _parse_expert_format_env()
        if requested_format == "native_fp4":
            use_native_fp4 = True
        elif requested_format == "w4afp8_mt":
            use_native_fp4 = False
        else:
            use_native_fp4 = (not has_w4a8_scale) and has_fp4_scale

        if use_native_fp4:
            intermediate = self.cfg.moe_intermediate_size
            hidden = self.cfg.hidden_size
            e_base = self.experts_per_rank
            e_alloc = max(e_base, int(self.expert_gate_up.shape[0]))
            # Reclaim unused W4A8 BF16 scale buffers before allocating FP4 scales.
            for scale_param in ("expert_gate_up_scale", "expert_down_scale"):
                old = getattr(self, scale_param)
                if old.numel() > 0:
                    self.register_parameter(
                        scale_param,
                        nn.Parameter(torch.empty(0, dtype=old.dtype, device=old.device), requires_grad=False),
                    )
            self.expert_gate_up_res = torch.empty(
                e_alloc, 2 * intermediate, hidden // FP4_WEIGHT_GROUP, dtype=torch.uint8, device=self.device
            )
            self.expert_gate_up_epi = torch.empty(
                e_alloc, 2 * intermediate, dtype=torch.float32, device=self.device
            )
            self.expert_down_res = torch.empty(
                e_alloc, hidden, intermediate // FP4_WEIGHT_GROUP, dtype=torch.uint8, device=self.device
            )
            self.expert_down_epi = torch.empty(
                e_alloc, hidden, dtype=torch.float32, device=self.device
            )
            if e_alloc > e_base:
                self.expert_gate_up.data[e_base:].zero_()
                self.expert_gate_up_res[e_base:].fill_(127)
                self.expert_gate_up_epi[e_base:].zero_()
                self.expert_down.data[e_base:].zero_()
                self.expert_down_res[e_base:].fill_(127)
                self.expert_down_epi[e_base:].zero_()
            for index in range(e_base):
                expert = self.first_expert + index
                if self._strided_experts:
                    expert = index * self.cfg.ep_size + self.cfg.ep_rank
                for projection, weight_out, res_out, epi_out in (
                    (
                        "w1",
                        self.expert_gate_up[index, :intermediate],
                        self.expert_gate_up_res[index, :intermediate],
                        self.expert_gate_up_epi[index, :intermediate],
                    ),
                    (
                        "w3",
                        self.expert_gate_up[index, intermediate:],
                        self.expert_gate_up_res[index, intermediate:],
                        self.expert_gate_up_epi[index, intermediate:],
                    ),
                    ("w2", self.expert_down[index], self.expert_down_res[index], self.expert_down_epi[index]),
                ):
                    name = f"{prefix}ffn.experts.{expert}.{projection}"
                    weight = lookup_state_tensor(state_dicts, f"{name}.weight")
                    scale = lookup_state_tensor(state_dicts, f"{name}.scale")
                    if weight is None or scale is None:
                        missing.append(name)
                        continue
                    if weight.element_size() != 1 or weight.shape != weight_out.shape:
                        raise ValueError(
                            f"{name}.weight must be packed E2M1 bytes with shape {tuple(weight_out.shape)}"
                        )
                    if scale.element_size() != 1 or scale.shape != res_out.shape:
                        raise ValueError(
                            f"{name}.scale must be UE8M0 group32 bytes with shape {tuple(res_out.shape)}"
                        )
                    res_cpu, epi_cpu = factor_fp4_scales_2d(scale)
                    weight_out.copy_(weight.contiguous().view(torch.int8))
                    res_out.copy_(res_cpu)
                    epi_out.copy_(epi_cpu)
                    loaded += 2
        else:
            if int(self.expert_gate_up.shape[0]) != self.experts_per_rank:
                self.register_parameter(
                    "expert_gate_up",
                    nn.Parameter(self.expert_gate_up.data[: self.experts_per_rank].contiguous(), requires_grad=False),
                )
            if int(self.expert_down.shape[0]) != self.experts_per_rank:
                self.register_parameter(
                    "expert_down",
                    nn.Parameter(self.expert_down.data[: self.experts_per_rank].contiguous(), requires_grad=False),
                )
            for index in range(self.experts_per_rank):
                expert = self.first_expert + index
                if self._strided_experts:
                    expert = index * self.cfg.ep_size + self.cfg.ep_rank
                for projection, weight_out, scale_out in (
                    (
                        "w1",
                        self.expert_gate_up[index, : self.cfg.moe_intermediate_size],
                        self.expert_gate_up_scale[index, : self.cfg.moe_intermediate_size],
                    ),
                    (
                        "w3",
                        self.expert_gate_up[index, self.cfg.moe_intermediate_size :],
                        self.expert_gate_up_scale[index, self.cfg.moe_intermediate_size :],
                    ),
                    ("w2", self.expert_down[index], self.expert_down_scale[index]),
                ):
                    name = f"{prefix}ffn.experts.{expert}.{projection}"
                    weight = lookup_state_tensor(state_dicts, f"{name}.weight")
                    scale = lookup_state_tensor(state_dicts, f"{name}.weight_scale_inv")
                    input_scale = lookup_state_tensor(state_dicts, f"{name}.input_scale")
                    if weight is None or scale is None or input_scale is None:
                        missing.append(name)
                        continue
                    if weight.dtype != torch.int8 or weight.shape != weight_out.shape:
                        raise ValueError(f"{name}.weight must be signed INT4 packed in int8 with shape {weight_out.shape}")
                    if scale.dtype != torch.float32 or scale.shape != scale_out.shape:
                        raise ValueError(f"{name}.weight_scale_inv must be FP32 group128 with shape {scale_out.shape}")
                    if input_scale.dtype != torch.bfloat16 or input_scale.numel() != 1:
                        raise ValueError(f"{name}.input_scale must be a scalar BF16 tensor")
                    value = float(input_scale.item())
                    if not math.isfinite(value) or value <= 0:
                        raise ValueError(f"{name}.input_scale must be finite and positive")
                    # Copy straight into the final allocation without a second stack.
                    weight_out.copy_(weight)
                    scale_out.copy_(scale)
                    if projection == "w2":
                        self._down_input_scale = max(self._down_input_scale, value)
                    else:
                        self._gate_up_input_scale = max(self._gate_up_input_scale, value)
                    loaded += 3
        for key, param in (("ffn.gate.weight", self.gate), ("ffn.gate.bias", self.gate_bias)):
            tensor = lookup_state_tensor(state_dicts, f"{prefix}{key}")
            if tensor is None:
                missing.append(f"{prefix}{key}")
                continue
            if tensor.shape != param.shape:
                raise ValueError(f"{prefix}{key} must have shape {param.shape}")
            param.copy_(tensor if permutation is None else tensor.index_select(0, permutation.to(tensor.device)))
            loaded += 1
        vision_bias = lookup_state_tensor(state_dicts, f"{prefix}ffn.gate.bias_vl")
        self.gate_bias_vl = None
        if vision_bias is not None:
            if vision_bias.shape != self.gate_bias.shape:
                raise ValueError(f"{prefix}ffn.gate.bias_vl must have shape {self.gate_bias.shape}")
            if permutation is not None:
                vision_bias = vision_bias.index_select(0, permutation.to(vision_bias.device))
            self.gate_bias_vl = nn.Parameter(
                vision_bias.to(dtype=torch.float32, device=self.device).contiguous(), requires_grad=False
            )
            loaded += 1
        for name in ("w1", "w3", "w2"):
            key = f"{prefix}ffn.shared_experts.{name}"
            weight = lookup_state_tensor(state_dicts, f"{key}.weight")
            scale = lookup_state_tensor(state_dicts, f"{key}.scale")
            if weight is None or scale is None:
                missing.append(key)
                continue
            weight_out = getattr(self, f"shared_{name}")
            if weight.dtype not in (torch.float8_e4m3fn, torch.uint8) or weight.shape != weight_out.shape:
                raise ValueError(f"{key}.weight must be E4M3FN with shape {weight_out.shape}")
            if self._eager_shared_bf16:
                weight_out.copy_(dequantize_attention_weight(weight, scale))
                loaded += 2
                continue
            scale_out = getattr(self, f"shared_{name}_scale")
            if scale.element_size() != 1 or scale.shape != scale_out.shape:
                raise ValueError(f"{key}.scale must be UE8M0 with shape {scale_out.shape}")
            weight_out.copy_(weight.contiguous().view(torch.float8_e4m3fn))
            exponents = scale.contiguous().view(torch.uint8).to(torch.int32)
            if torch.any(exponents == 255):
                raise ValueError(f"{key}.scale contains a UE8M0 NaN")
            bits = torch.where(exponents == 0, 0x00400000, exponents << 23)
            scale_out.copy_(bits.view(torch.float32))
            loaded += 2
        if missing:
            self._gate_up_input_scale = 0.0
            self._down_input_scale = 0.0
            self._is_native_fp4 = False
        else:
            if self._shared_max_rows > 0:
                self._prepare_shared_tp8()
                if self._mk_pf_fp8_dense:
                    self._enable_shared_rowwise_fp8()
            if use_native_fp4:
                self._is_native_fp4 = True
                if self.expert_gate_up.size(1) % 16 == 0:
                    self._interleave_fp4_gate_up_blk8_inplace()
                if self.device.type == "musa":
                    from xllm.python_v2.platforms.musa.ops.mate.deepseek_v41 import resolve_fp4_mate_dir

                    self._fp4_mate_dir = resolve_fp4_mate_dir()
                    if ops.deepseek_v41_fp4_v2_available(self._fp4_gu_so, self._fp4_dn_so):
                        ops.deepseek_v41_fp4_v2_warmup(
                            self.expert_gate_up, self._fp4_down_input_scale, self._fp4_gu_so, self._fp4_dn_so
                        )
                    from xllm.python_v2.platforms.musa.models.deepseek_v41_eplb import (
                        eplb_profile_dir,
                        register_eplb_layer_after_loading,
                    )

                    self._eplb_profile = (
                        bool(eplb_profile_dir())
                        and self.cfg.n_routed_experts == 384
                        and self.cfg.ep_size == 8
                    )
                    register_eplb_layer_after_loading(self)
                if self.layer_id == 0 and self.cfg.tp_rank == 0:
                    logger.info(
                        f"V41_PY_NATIVE_FP4_LOADED E={self.experts_per_rank} strided={int(self._strided_experts)} "
                        f"blk8={int(self._fp4_blk8)} down_scale={self._fp4_down_input_scale} "
                        f"mate_dir={self._fp4_mate_dir}"
                    )
            elif (
                self.device.type == "musa"
                and self._down_input_scale > 0.0
                and self.expert_gate_up.size(1) % 16 == 0
            ):
                self._interleave_gate_up_blk8_inplace()
        return loaded, missing

    def _interleave_fp4_gate_up_blk8_inplace(self) -> None:
        assert self.expert_gate_up_res is not None and self.expert_gate_up_epi is not None
        two_i = self.expert_gate_up.size(1)
        nb = (two_i // 2) // 8
        wk = self.expert_gate_up.size(2)
        rk = self.expert_gate_up_res.size(2)
        for expert in range(self.experts_per_rank):
            weight_e = self.expert_gate_up[expert]
            weight_e.copy_(weight_e.view(2, nb, 8, wk).permute(1, 0, 2, 3).contiguous().view(two_i, wk))
            res_e = self.expert_gate_up_res[expert]
            res_e.copy_(res_e.view(2, nb, 8, rk).permute(1, 0, 2, 3).contiguous().view(two_i, rk))
            epi_e = self.expert_gate_up_epi[expert]
            epi_e.copy_(epi_e.view(2, nb, 8).permute(1, 0, 2).contiguous().view(two_i))
        self._fp4_blk8 = True

    def _weights_ready(self) -> bool:
        if self._is_native_fp4:
            return (
                self.expert_gate_up_res is not None
                and self.expert_gate_up_epi is not None
                and self.expert_down_res is not None
                and self.expert_down_epi is not None
                and self._fp4_down_input_scale > 0.0
            )
        return self._gate_up_input_scale > 0.0 and self._down_input_scale > 0.0

    def _interleave_gate_up_blk8_inplace(self) -> None:
        two_i = self.expert_gate_up.size(1)
        nb = (two_i // 2) // 8
        wk = self.expert_gate_up.size(2)
        wsk = self.expert_gate_up_scale.size(2)
        for expert in range(self.experts_per_rank):
            weight_e = self.expert_gate_up[expert]
            weight_e.copy_(weight_e.view(2, nb, 8, wk).permute(1, 0, 2, 3).contiguous().view(two_i, wk))
            scale_e = self.expert_gate_up_scale[expert]
            scale_e.copy_(scale_e.view(2, nb, 8, wsk).permute(1, 0, 2, 3).contiguous().view(two_i, wsk))
        ops.deepseek_v41_w4a8_prewarm_const_scale(self.expert_gate_up, self._down_input_scale)
        if self._w9z_decode_ragged:
            if self._gate_up_input_scale > 0.0:
                ops.deepseek_v41_w4a8_prewarm_const_scale(self.expert_gate_up, self._gate_up_input_scale)
            if getattr(self, "_has_prewarm_zero_ids", _xllm_op_available("deepseek_v41_w4a8_prewarm_zero_ids")):
                ops.deepseek_v41_w4a8_prewarm_zero_ids(self.expert_gate_up)
        self._w9p_blk8 = True

    def _prepare_shared_tp8(self) -> None:
        width = self.cfg.moe_intermediate_size // self.cfg.ep_size
        start = self.cfg.ep_rank * width
        gate = self.shared_w1.narrow(0, start, width)
        up = self.shared_w3.narrow(0, start, width)
        self._shared_w13_local = torch.cat((gate, up))
        self._shared_w2_local = self.shared_w2.narrow(1, start, width).contiguous()
        if (
            self._decode_fp8_shared
            and self._has_rowwise_fp8_pad16
            and self._has_swiglu_rowwise_fp8_pad16
        ):
            def _quant_t(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                wf = w_bf16.float()
                sc = (wf.abs().amax(dim=1, keepdim=True) / 448.0).clamp_min(1.0e-12)
                q = (wf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                return q.t(), sc.t().contiguous()

            self._shared_w13_tp8_fp8_t, self._shared_w13_tp8_col_scale = _quant_t(self._shared_w13_local)
            self._shared_w2_tp8_fp8_t, self._shared_w2_tp8_col_scale = _quant_t(self._shared_w2_local)
            if "DECODE_FP8_SHARED_READY" not in _LOGGED_OVERLAP_MARKERS:
                _LOGGED_OVERLAP_MARKERS.add("DECODE_FP8_SHARED_READY")
                logger.info(
                    f"V41_PY_DECODE_FP8_SHARED_READY layer={self.layer_id} min_m={self._decode_fp8_shared_min_m}"
                )

    def _run_shared_tp8(self, hidden: torch.Tensor) -> torch.Tensor:
        rows = hidden.size(0)
        if (
            self._decode_fp8_shared
            and self._shared_w13_tp8_fp8_t is not None
            and self._shared_w2_tp8_fp8_t is not None
            and rows > 0
            and rows >= self._decode_fp8_shared_min_m
            and hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
        ):
            xf, xs = ops.deepseek_v41_mk_bf16_to_rowwise_fp8_pad16(hidden)
            gu = torch._scaled_mm(
                xf,
                self._shared_w13_tp8_fp8_t,
                scale_a=xs,
                scale_b=self._shared_w13_tp8_col_scale,
                out_dtype=torch.bfloat16,
            )
            af, asc = ops.deepseek_v41_mk_swiglu_rowwise_fp8_pad16(gu, rows, self.swiglu_limit)
            out = torch._scaled_mm(
                af,
                self._shared_w2_tp8_fp8_t,
                scale_a=asc,
                scale_b=self._shared_w2_tp8_col_scale,
                out_dtype=torch.bfloat16,
            )[:rows]
            if "DECODE_FP8_SHARED" not in _LOGGED_OVERLAP_MARKERS:
                _LOGGED_OVERLAP_MARKERS.add("DECODE_FP8_SHARED")
                logger.info(f"V41_PY_DECODE_FP8_SHARED_ACTIVE rows={rows}")
            return out
        assert self._shared_w13_local is not None and self._shared_w2_local is not None
        return ops.deepseek_v41_shared_wmma(
            hidden, self._shared_w13_local, self._shared_w2_local, self.swiglu_limit
        )

    def _enable_shared_rowwise_fp8(self) -> None:
        if self.shared_w1.numel() == 0 or self.shared_w3.numel() == 0 or self.shared_w2.numel() == 0:
            raise RuntimeError("Shared expert BF16 weights were already released; cannot re-enable rowwise FP8")
        if not (
            _xllm_op_available("deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
            and _xllm_op_available("deepseek_v41_mk_swiglu_rowwise_fp8_pad16")
        ):
            raise RuntimeError(
                "Shared expert rowwise FP8 requires deepseek_v41_mk_bf16_to_rowwise_fp8_pad16 "
                "and deepseek_v41_mk_swiglu_rowwise_fp8_pad16"
            )

        def _quant_t(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            wf = w_bf16.float()
            sc = (wf.abs().amax(dim=1, keepdim=True) / 448.0).clamp_min(1.0e-12)
            q = (wf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            return q.t(), sc.t().contiguous()

        gu = torch.cat((self.shared_w1, self.shared_w3), dim=0).contiguous()
        self._shared_gu_fp8_t, self._shared_gu_col_scale = _quant_t(gu)
        self._shared_dn_fp8_t, self._shared_dn_col_scale = _quant_t(self.shared_w2)
        del gu
        for name in ("shared_w1", "shared_w3", "shared_w2"):
            old = getattr(self, name)
            self.register_parameter(
                name,
                nn.Parameter(torch.empty(0, dtype=old.dtype, device=old.device), requires_grad=False),
            )
        if self.layer_id == 0 and self.cfg.tp_rank == 0:
            logger.info(
                f"V41_PY_MK_SHARED_ROWWISE_FP8_READY K={self.cfg.hidden_size} inter={self.cfg.moe_intermediate_size}"
            )

    def _compute_shared_tp8(self, hidden: torch.Tensor) -> torch.Tensor:
        assert self._shared_w13_local is not None and self._shared_w2_local is not None
        if hidden.size(0) <= self._shared_max_rows:
            return ops.deepseek_v41_shared_wmma(
                hidden, self._shared_w13_local, self._shared_w2_local, self.swiglu_limit
            )
        packed = torch.nn.functional.linear(hidden, self._shared_w13_local)
        mid = hidden.new_empty((hidden.size(0), self._shared_w2_local.size(1)))
        ops.deepseek_v4_shared_swiglu(packed, self.swiglu_limit, mid)
        return torch.nn.functional.linear(mid, self._shared_w2_local).contiguous()

    def _has_common_gather_scale(self, device: torch.device) -> bool:
        if self._common_gather_scale is not None:
            return self._common_gather_scale
        group = distributed.tp_group(device)
        lo = torch.tensor([self._gate_up_input_scale], dtype=torch.float32, device=device)
        hi = lo.clone()
        torch.distributed.all_reduce(lo, op=torch.distributed.ReduceOp.MIN, group=group)
        torch.distributed.all_reduce(hi, op=torch.distributed.ReduceOp.MAX, group=group)
        self._common_gather_scale = bool(lo.item() == hi.item())
        return self._common_gather_scale

    def _has_ragged_backend(self, rows: int, device: torch.device) -> bool:
        if self._is_native_fp4:
            return bool(self._fp4_mate_dir) or device.type == "cpu"
        return bool(self._ragged_provider) or (device.type == "musa" and rows <= _W4A8_BUILTIN_RAGGED_MAX_ROWS)

    def partitioned_prefill_fp8_scale(
        self, shard: Dsv41PrefillShard | None, device: torch.device
    ) -> float | None:
        if self._is_native_fp4:
            # Native MXFP4 uses per-token dynamic FP8 quantization inside
            # fp4_pack_gather_fp8[_gate_u8], not static W4A8 RMSNorm quantization.
            return None
        if (
            shard is None
            or device.type != "musa"
            or shard.world != 8
            or not self._prefill_fp8_ep_gather
            or not self._has_ragged_backend(shard.count, device)
            or shard.count < self._ragged_min_rows
            or shard.count > W4A8_RAGGED_MAX_ROWS
            or self._gate_up_input_scale <= 0
            or not self._has_common_gather_scale(device)
        ):
            return None
        return self._gate_up_input_scale

    def _forward_fp4_prefill_auto(
        self,
        input_tensor: torch.Tensor,
        expert_ids: torch.Tensor,
        route_weights: torch.Tensor,
        *,
        output_bf16: bool,
        output_row_align: int = 1,
    ) -> torch.Tensor:
        eplb_state = getattr(self, "_eplb_state", None)
        if eplb_state is not None:
            expert_ids = eplb_state.remap_and_count(expert_ids, is_decode=False, do_count=True)
        if input_tensor.device.type != "musa":
            out = self._forward_fp4_cpu_reference(
                input_tensor, expert_ids, route_weights, output_bf16=output_bf16, already_remapped=True
            )
            if output_row_align > 1 and out.size(0) > 0:
                aligned = ((out.size(0) + output_row_align - 1) // output_row_align) * output_row_align
                if aligned > out.size(0):
                    out = torch.nn.functional.pad(out, (0, 0, 0, aligned - out.size(0)))
            return out
        assert self.expert_gate_up_res is not None and self.expert_gate_up_epi is not None
        assert self.expert_down_res is not None and self.expert_down_epi is not None
        return ops.deepseek_v41_fp4_forward_prefill_auto(
            input_tensor,
            expert_ids,
            route_weights,
            self.expert_gate_up,
            self.expert_gate_up_res,
            self.expert_gate_up_epi,
            self.expert_down,
            self.expert_down_res,
            self.expert_down_epi,
            self.first_expert,
            self.swiglu_limit,
            self._fp4_down_input_scale,
            self._fp4_mate_dir,
            self._fp4_gu_so,
            self._fp4_dn_so,
            self._fp4_m32_so,
            output_bf16,
            self._fp4_blk8,
            self._fp4_compact_max_rows,
            output_row_align,
        )

    def _forward_fp4_partitioned_prefill(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        image_token_id: int,
        shard: Dsv41PrefillShard,
        rs_row_align: int,
    ) -> torch.Tensor:
        rows = shard.count
        use_fp8_gather = self._fp4_prefill_fp8_ag and hidden.device.type == "musa" and shard.world == 8
        use_fused_gate_ag = (
            use_fp8_gather
            and self._fp4_fuse_gate_ag
            and self._fp4_fuse_min_rows <= rows <= self._fp4_fuse_max_rows
            and (hidden.size(1) % 16) == 0
            and _xllm_op_available("deepseek_v41_fp4_pack_gather_fp8_gate_u8")
            and _xllm_op_available("deepseek_v41_fp4_unpack_gate_from_packed_u8")
        )
        if use_fused_gate_ag:
            route_weights, expert_ids = self._route(hidden, input_ids.reshape(-1), image_token_id)
            padded_h = shard.pad(hidden).contiguous()
            padded_w = shard.pad(route_weights).contiguous()
            padded_ids = shard.pad(expert_ids).contiguous()
            packed_u8 = ops.deepseek_v41_fp4_pack_gather_fp8_gate_u8(padded_h, padded_w, padded_ids)
            all_packed = _allgather_packed_fp8_gate(packed_u8, shard.world, rows)
            route_weights, expert_ids = ops.deepseek_v41_fp4_unpack_gate_from_packed_u8(
                all_packed, hidden.size(1), route_weights.size(1)
            )
            # Zero-copy 16B-aligned strided view accepted directly by fp4_forward_prefill_auto.
            routed_input = all_packed[:, : hidden.size(1) + 16]
            if "FP4_PF_FUSE_GATE_AG" not in _LOGGED_OVERLAP_MARKERS:
                _LOGGED_OVERLAP_MARKERS.add("FP4_PF_FUSE_GATE_AG")
                logger.info(
                    f"V41_PY_FP4_PF_FUSE_GATE_AG_ACTIVE rows={rows} "
                    f"stride_b={packed_u8.size(1)} topk={route_weights.size(1)}"
                )
        else:
            to_send = ops.deepseek_v41_fp4_pack_gather_fp8(hidden) if use_fp8_gather else hidden
            if self._overlap_input_ag_gate and shard.world == 8 and hidden.device.type == "musa":
                group = distributed.tp_group(to_send.device)
                padded_send = shard.pad(to_send).contiguous()
                ag_work = None
                ipc_gathered = distributed.try_ipc_allgather(padded_send, world_size=shard.world)
                if ipc_gathered is not None:
                    gathered_buf = ipc_gathered.reshape(shard.world * padded_send.size(0), *padded_send.shape[1:])
                else:
                    gathered_buf = padded_send.new_empty((shard.world * padded_send.size(0), *padded_send.shape[1:]))
                    ag_work = torch.distributed.all_gather_into_tensor(
                        gathered_buf, padded_send, group=group, async_op=True
                    )
                route_weights, expert_ids = self._route(hidden, input_ids.reshape(-1), image_token_id)
                if ag_work is not None:
                    ag_work.wait()
                routed_input = gathered_buf[:rows]
            else:
                route_weights, expert_ids = self._route(hidden, input_ids.reshape(-1), image_token_id)
                routed_input = shard.gather(to_send)
            packed = torch.cat((route_weights.view(torch.int32), expert_ids.int()), dim=1)
            scores, experts = shard.gather(packed).chunk(2, dim=1)
            route_weights = scores.contiguous().view(torch.float32)
            expert_ids = experts.long().contiguous()
        do_prof = getattr(self, "_eplb_profile", False) and hidden.device.type == "musa" and rows >= 1024
        if do_prof:
            torch.musa.synchronize(hidden.device)
            t_moe0 = time.perf_counter()
        routed = self._forward_fp4_prefill_auto(
            routed_input,
            expert_ids,
            route_weights,
            output_bf16=self._prefill_bf16_reduce,
            output_row_align=rs_row_align,
        )
        if do_prof:
            torch.musa.synchronize(hidden.device)
            moe_ms = (time.perf_counter() - t_moe0) * 1000.0
            t_rs0 = time.perf_counter()
        if self._prefill_bf16_reduce:
            out = self._reduce_prefill(routed, hidden, shard)
        else:
            if routed.size(0) > rows:
                routed = routed[:rows]
            if self.cfg.ep_size > 1:
                reduce_moe_ep(routed)
            out = (shard.select(routed) + self._shared_expert(hidden)).to(hidden.dtype)
        if do_prof:
            torch.musa.synchronize(hidden.device)
            rs_ms = (time.perf_counter() - t_rs0) * 1000.0
            from xllm.python_v2.platforms.musa.models.deepseek_v41_eplb import get_eplb_manager

            get_eplb_manager().record_profile_step(
                layer_id=self.layer_id,
                ep_rank=self.cfg.ep_rank,
                ep_size=self.cfg.ep_size,
                e_phys=self.experts_per_rank,
                G=self.cfg.n_routed_experts,
                expert_ids=expert_ids,
                is_prefill=True,
                moe_ms=moe_ms,
                rs_ms=rs_ms,
            )
        if getattr(self, "_eplb_state", None) is not None:
            from xllm.python_v2.platforms.musa.models.deepseek_v41_eplb import get_eplb_manager

            get_eplb_manager().on_layer_complete(
                self.layer_id, rows, is_prefill_wide=True, device=hidden.device
            )
        return out

    def _forward_fp4_cpu_reference(
        self,
        hidden: torch.Tensor,
        expert_ids: torch.Tensor,
        route_weights: torch.Tensor,
        *,
        output_bf16: bool,
        already_remapped: bool = False,
    ) -> torch.Tensor:
        assert self.expert_gate_up_res is not None and self.expert_gate_up_epi is not None
        assert self.expert_down_res is not None and self.expert_down_epi is not None
        eplb_state = getattr(self, "_eplb_state", None)
        if eplb_state is not None and not already_remapped:
            expert_ids = eplb_state.remap_and_count(expert_ids, is_decode=True, do_count=True)
        rows, width = hidden.shape
        out = torch.zeros((rows, width), dtype=torch.float32, device=hidden.device)
        x_f32 = hidden.float()
        two_i = self.expert_gate_up.size(1)
        half_i = two_i // 2
        for local_e in range(self.experts_per_rank):
            global_e = self.first_expert + local_e
            matches = (expert_ids == global_e).nonzero(as_tuple=False)
            if matches.numel() == 0:
                continue
            tok_idx = matches[:, 0]
            slot_idx = matches[:, 1]
            gu_w = dequant_mxfp4_weight(
                self.expert_gate_up[local_e],
                self.expert_gate_up_res[local_e],
                self.expert_gate_up_epi[local_e],
                dtype=torch.float32,
            )
            dn_w = dequant_mxfp4_weight(
                self.expert_down[local_e],
                self.expert_down_res[local_e],
                self.expert_down_epi[local_e],
                dtype=torch.float32,
            )
            if self._fp4_blk8:
                nb = half_i // 8
                gu_w = gu_w.view(nb, 2, 8, width).permute(1, 0, 2, 3).reshape(two_i, width)
            gu = torch.nn.functional.linear(x_f32.index_select(0, tok_idx), gu_w)
            gate = gu[:, :half_i].clamp(max=self.swiglu_limit)
            up = gu[:, half_i:].clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            act = torch.nn.functional.silu(gate) * up
            proj = torch.nn.functional.linear(act, dn_w)
            w = route_weights[tok_idx, slot_idx].float().unsqueeze(1)
            out.index_add_(0, tok_idx, proj * w)
        return out.to(torch.bfloat16) if output_bf16 else out

    def forward(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        image_token_id: int = -1,
        *,
        shard: Dsv41PrefillShard | None = None,
        is_spec_verify: bool = False,
        full_prefill_window: bool = False,
        local_fp8: torch.Tensor | None = None,
        local_fp8_scale: float | None = None,
    ) -> torch.Tensor:
        if hidden.ndim != 2 or hidden.dtype != torch.bfloat16 or hidden.shape[1] != self.cfg.hidden_size:
            raise ValueError("DSV4.1 W4A8 experts require two-dimensional BF16 input with the model's hidden width")
        if (
            input_ids.numel() != hidden.shape[0]
            or input_ids.dtype not in (torch.int32, torch.int64)
            or input_ids.device != hidden.device
        ):
            raise ValueError("DSV4.1 MoE requires one integer token ID per hidden row")
        rows = hidden.shape[0] if shard is None else shard.count
        if not rows:
            return hidden
        if not self._weights_ready():
            raise RuntimeError("DSV4.1 expert checkpoint weights and scales must be loaded")
        if rows > W4A8_RAGGED_MAX_ROWS:
            raise ValueError(f"DSV4.1 MoE supports at most {W4A8_RAGGED_MAX_ROWS} rows per step")
        is_capturing = (
            hidden.device.type == "musa"
            and callable(getattr(torch.musa, "is_current_stream_capturing", None))
            and bool(torch.musa.is_current_stream_capturing())
        )
        has_ragged_backend = self._has_ragged_backend(rows, hidden.device)
        use_ragged = has_ragged_backend and rows >= self._ragged_min_rows and not is_capturing
        if rows > W4A8_PADDED_MAX_ROWS and not has_ragged_backend:
            raise RuntimeError("DSV4.1 wide MoE prefill requires XLLM_DSV41_PREFILL_RAGGED_S4FP8_DIR or FP4 MATE provider")
        rs_row_align = (shard.world if shard is not None else self.cfg.tp_size) if self._prefill_bf16_reduce else 1
        hidden = hidden.contiguous()
        if shard is not None and use_ragged:
            global _PREFILL_ALLOC_WARMUP_DONE
            if self._prefill_alloc_warmup and not _PREFILL_ALLOC_WARMUP_DONE and hidden.device.type == "musa":
                _PREFILL_ALLOC_WARMUP_DONE = True
                _prewarm_prefill_allocator(hidden.device)
            if self._is_native_fp4:
                return self._forward_fp4_partitioned_prefill(hidden, input_ids, image_token_id, shard, rs_row_align)
            use_fp8_gather = (
                self._prefill_fp8_ep_gather
                and hidden.device.type == "musa"
                and shard.world == 8
                and self._has_common_gather_scale(hidden.device)
            )
            if use_fp8_gather:
                if (
                    local_fp8 is not None
                    and local_fp8.shape == hidden.shape
                    and local_fp8.dtype == torch.uint8
                    and local_fp8.device == hidden.device
                    and local_fp8_scale == self._gate_up_input_scale
                ):
                    to_send = local_fp8 if local_fp8.is_contiguous() else local_fp8.contiguous()
                else:
                    to_send = ops.deepseek_v41_pack_gather_fp8(hidden, self._gate_up_input_scale)
            else:
                to_send = hidden
            if (
                getattr(self, "_fuse_fp8_gate_ag", False)
                and use_fp8_gather
                and shard.world == 8
                and hidden.device.type == "musa"
                and to_send.ndim == 2
                and to_send.dtype == torch.uint8
                and (to_send.size(1) % 16) == 0
                and getattr(self, "_has_pack_fp8_gate_u8", _xllm_op_available("deepseek_v41_prefill_pack_fp8_gate_u8"))
                and getattr(
                    self, "_has_unpack_fp8_gate_u8", _xllm_op_available("deepseek_v41_prefill_unpack_fp8_gate_u8")
                )
            ):
                route_weights, expert_ids = self._route(hidden, input_ids.reshape(-1), image_token_id)
                padded_fp8 = shard.pad(to_send).contiguous()
                padded_w = shard.pad(route_weights).contiguous()
                padded_ids = shard.pad(expert_ids).contiguous()
                packed_u8 = ops.deepseek_v41_prefill_pack_fp8_gate_u8(padded_fp8, padded_w, padded_ids)
                all_packed = _allgather_packed_fp8_gate(packed_u8, shard.world, shard.count)
                routed_input, route_weights, expert_ids = ops.deepseek_v41_prefill_unpack_fp8_gate_u8(
                    all_packed, to_send.size(1), route_weights.size(1)
                )
                if "MK_PF_FUSE_FP8_GATE_AG" not in _LOGGED_OVERLAP_MARKERS:
                    _LOGGED_OVERLAP_MARKERS.add("MK_PF_FUSE_FP8_GATE_AG")
                    logger.info(
                        f"V41_PY_MK_PF_FUSE_FP8_GATE_AG_ACTIVE rows={shard.count} "
                        f"stride_b={packed_u8.size(1)} topk={route_weights.size(1)}"
                    )
                routed = ops.deepseek_v41_prefill_ragged_experts(
                    routed_input,
                    expert_ids,
                    route_weights,
                    self.expert_gate_up,
                    self.expert_gate_up_scale,
                    self.expert_down,
                    self.expert_down_scale,
                    self.first_expert,
                    self._gate_up_input_scale,
                    self._down_input_scale,
                    self.swiglu_limit,
                    self._ragged_provider,
                    self._prefill_bf16_reduce,
                    rs_row_align,
                )
                if self._prefill_bf16_reduce:
                    out_pf = self._reduce_prefill(routed, hidden, shard)
                    if getattr(self, "_eplb_state", None) is not None:
                        from xllm.python_v2.platforms.musa.models.deepseek_v41_eplb import get_eplb_manager

                        get_eplb_manager().on_layer_complete(
                            self.layer_id, rows, is_prefill_wide=(not is_spec_verify and rows >= 1024), device=hidden.device
                        )
                    return out_pf
                if routed.size(0) > rows:
                    routed = routed[:rows]
                if self.cfg.ep_size > 1:
                    reduce_moe_ep(routed)
                return (shard.select(routed) + self._shared_expert(hidden)).to(hidden.dtype)
            if self._overlap_input_ag_gate and shard.world == 8 and hidden.device.type == "musa":
                group = distributed.tp_group(to_send.device)
                padded_send = shard.pad(to_send).contiguous()
                used_ipc_in_ag = False
                ag_work = None
                ipc_gathered = distributed.try_ipc_allgather(padded_send, world_size=shard.world)
                if ipc_gathered is not None:
                    gathered_buf = ipc_gathered.reshape(shard.world * padded_send.size(0), *padded_send.shape[1:])
                    used_ipc_in_ag = True
                else:
                    gathered_buf = padded_send.new_empty((shard.world * padded_send.size(0), *padded_send.shape[1:]))
                    ag_work = torch.distributed.all_gather_into_tensor(
                        gathered_buf, padded_send, group=group, async_op=True
                    )
                route_weights, expert_ids = self._route(hidden, input_ids.reshape(-1), image_token_id)
                if ag_work is not None:
                    ag_work.wait()
                routed_input = gathered_buf[: shard.count]
                if (
                    not (self._w9w_zero_sync_prefill and shard.count <= self._w9w_zero_sync_prefill_max_rows)
                    and getattr(
                        self,
                        "_has_ragged_meta_begin",
                        _xllm_op_available("deepseek_v41_prefill_ragged_metadata_begin"),
                    )
                    and getattr(
                        self,
                        "_has_ragged_meta_finish",
                        _xllm_op_available("deepseek_v41_prefill_ragged_metadata_finish"),
                    )
                    and getattr(
                        self,
                        "_has_ragged_experts_prepared",
                        _xllm_op_available("deepseek_v41_prefill_ragged_experts_prepared"),
                    )
                ):
                    packed = torch.cat((route_weights.view(torch.int32), expert_ids.int()), dim=1)
                    scores, experts = shard.gather(packed).chunk(2, dim=1)
                    route_weights = scores.contiguous().view(torch.float32)
                    expert_ids = experts.long().contiguous()
                    counts, offsets, links, meta_handle = ops.deepseek_v41_prefill_ragged_metadata_begin(
                        expert_ids,
                        self.first_expert,
                        self.experts_per_rank,
                        hidden.size(1),
                        self.cfg.moe_intermediate_size,
                    )
                    precomputed_total = ops.deepseek_v41_prefill_ragged_metadata_finish(meta_handle)
                    marker_key = f"OVERLAP_RAGGED_META_{int(used_ipc_in_ag)}"
                    if marker_key not in _LOGGED_OVERLAP_MARKERS:
                        _LOGGED_OVERLAP_MARKERS.add(marker_key)
                        logger.info(
                            f"V41_PY_OVERLAP_RAGGED_META_ACTIVE rows={rows} fp8={int(use_fp8_gather)} "
                            f"ipc_in={int(used_ipc_in_ag)}"
                        )
                    routed = ops.deepseek_v41_prefill_ragged_experts_prepared(
                        routed_input,
                        expert_ids,
                        route_weights,
                        self.expert_gate_up,
                        self.expert_gate_up_scale,
                        self.expert_down,
                        self.expert_down_scale,
                        self.first_expert,
                        self._gate_up_input_scale,
                        self._down_input_scale,
                        self.swiglu_limit,
                        self._ragged_provider,
                        self._prefill_bf16_reduce,
                        counts,
                        offsets,
                        links,
                        precomputed_total,
                        rs_row_align,
                    )
                    if self._prefill_bf16_reduce:
                        return self._reduce_prefill(routed, hidden, shard)
                    if routed.size(0) > rows:
                        routed = routed[:rows]
                    if self.cfg.ep_size > 1:
                        reduce_moe_ep(routed)
                    return (shard.select(routed) + self._shared_expert(hidden)).to(hidden.dtype)
                if "OVERLAP_INPUT_AG_GATE" not in _LOGGED_OVERLAP_MARKERS:
                    _LOGGED_OVERLAP_MARKERS.add("OVERLAP_INPUT_AG_GATE")
                    logger.info(
                        f"V41_PY_OVERLAP_INPUT_AG_GATE_ACTIVE rows={rows} fp8={int(use_fp8_gather)} "
                        f"ipc_in={int(used_ipc_in_ag)}"
                    )
            else:
                route_weights, expert_ids = self._route(hidden, input_ids.reshape(-1), image_token_id)
                routed_input = shard.gather(to_send)
            packed = torch.cat((route_weights.view(torch.int32), expert_ids.int()), dim=1)
            scores, experts = shard.gather(packed).chunk(2, dim=1)
            route_weights = scores.contiguous().view(torch.float32)
            expert_ids = experts.long().contiguous()
            routed = ops.deepseek_v41_prefill_ragged_experts(
                routed_input,
                expert_ids,
                route_weights,
                self.expert_gate_up,
                self.expert_gate_up_scale,
                self.expert_down,
                self.expert_down_scale,
                self.first_expert,
                self._gate_up_input_scale,
                self._down_input_scale,
                self.swiglu_limit,
                self._ragged_provider,
                self._prefill_bf16_reduce,
                rs_row_align,
            )
            if self._prefill_bf16_reduce:
                return self._reduce_prefill(routed, hidden, shard)
            if routed.size(0) > rows:
                routed = routed[:rows]
            if self.cfg.ep_size > 1:
                reduce_moe_ep(routed)
            return (shard.select(routed) + self._shared_expert(hidden)).to(hidden.dtype)
        route_weights, expert_ids = self._route(hidden, input_ids.reshape(-1), image_token_id)
        if shard is not None:
            packed = torch.cat((route_weights.view(torch.int32), expert_ids.int()), dim=1)
            scores, experts = shard.gather(packed).chunk(2, dim=1)
            route_weights = scores.contiguous().view(torch.float32)
            expert_ids = experts.long().contiguous()
        use_w6k_nonpart = (
            self._w6k_nonpart_bf16
            and not is_capturing
            and shard is None
            and not is_spec_verify
            and 129 <= rows <= self._w6k_nonpart_max_rows
            and self._shared_w13_local is not None
            and self._shared_w2_local is not None
        )
        # Only replicated inputs can combine this rank's shared slice before expert reduction.
        shared_tp8 = (
            shard is None
            and self._shared_w13_local is not None
            and self._shared_w2_local is not None
            and (((is_spec_verify or full_prefill_window) and rows <= self._shared_max_rows) or use_w6k_nonpart)
        )
        shared_overlap_out: torch.Tensor | None = None
        shared_join_stream: tuple[object, object] | None = None
        if (
            shared_tp8
            and self._shared_overlap
            and hidden.device.type == "musa"
            and (use_w6k_nonpart or rows <= W4A8_PADDED_MAX_ROWS)
        ):
            hidden_c = hidden.contiguous()
            main_stream = torch.musa.current_stream(hidden_c.device)
            side_stream, fork_ev, join_ev = _shared_overlap_context(hidden_c.device)
            if side_stream != main_stream:
                fork_ev.record(main_stream)
                side_stream.wait_event(fork_ev)
                hidden_c.record_stream(side_stream)
                with torch.musa.stream(side_stream):
                    shared_overlap_out = self._compute_shared_tp8(hidden_c)
                join_ev.record(side_stream)
                shared_join_stream = (main_stream, join_ev)
                hidden = hidden_c
                if "LATE_SHARED_OVERLAP" not in _LOGGED_OVERLAP_MARKERS:
                    _LOGGED_OVERLAP_MARKERS.add("LATE_SHARED_OVERLAP")
                    logger.info(f"V41_PY_LATE_SHARED_OVERLAP_ACTIVE rows={rows}")
        try:
            if use_w6k_nonpart:
                if use_ragged:
                    if self._is_native_fp4:
                        routed = self._forward_fp4_prefill_auto(
                            hidden,
                            expert_ids,
                            route_weights,
                            output_bf16=True,
                        )
                    else:
                        routed = ops.deepseek_v41_prefill_ragged_experts(
                            hidden,
                            expert_ids,
                            route_weights,
                            self.expert_gate_up,
                            self.expert_gate_up_scale,
                            self.expert_down,
                            self.expert_down_scale,
                            self.first_expert,
                            self._gate_up_input_scale,
                            self._down_input_scale,
                            self.swiglu_limit,
                            self._ragged_provider,
                            True,
                        )
                else:
                    routed = self._forward_padded(hidden, expert_ids, route_weights, output_bf16=True)
                if "W6K_NONPART_BF16_PREFILL" not in _LOGGED_OVERLAP_MARKERS:
                    _LOGGED_OVERLAP_MARKERS.add("W6K_NONPART_BF16_PREFILL")
                    logger.info(f"V41_PY_W6K_NONPART_BF16_PREFILL_ACTIVE rows={rows} ragged={int(use_ragged)}")
            elif rows > W4A8_PADDED_MAX_ROWS or (use_ragged and not is_spec_verify and not shared_tp8):
                if self._is_native_fp4:
                    routed = self._forward_fp4_prefill_auto(
                        hidden if shard is None else shard.gather(hidden),
                        expert_ids,
                        route_weights,
                        output_bf16=self._prefill_bf16_reduce,
                        output_row_align=rs_row_align,
                    )
                else:
                    routed = ops.deepseek_v41_prefill_ragged_experts(
                        hidden if shard is None else shard.gather(hidden),
                        expert_ids,
                        route_weights,
                        self.expert_gate_up,
                        self.expert_gate_up_scale,
                        self.expert_down,
                        self.expert_down_scale,
                        self.first_expert,
                        self._gate_up_input_scale,
                        self._down_input_scale,
                        self.swiglu_limit,
                        self._ragged_provider,
                        self._prefill_bf16_reduce,
                        rs_row_align,
                    )
                if self._prefill_bf16_reduce:
                    out_pf = self._reduce_prefill(routed, hidden, shard)
                    if getattr(self, "_eplb_state", None) is not None:
                        from xllm.python_v2.platforms.musa.models.deepseek_v41_eplb import get_eplb_manager

                        get_eplb_manager().on_layer_complete(
                            self.layer_id, rows, is_prefill_wide=(not is_spec_verify and rows >= 1024), device=hidden.device
                        )
                    return out_pf
                if routed.size(0) > rows:
                    routed = routed[:rows]
            else:
                routed = self._forward_padded(hidden, expert_ids, route_weights, output_bf16=shared_tp8)
        finally:
            if shared_join_stream is not None:
                main_stream, join_ev = shared_join_stream
                main_stream.wait_event(join_ev)
                if shared_overlap_out is not None:
                    shared_overlap_out.record_stream(main_stream)
                shared_join_stream = None
        if shared_tp8:
            # The local shared projection contributes only this rank's columns.
            shared = shared_overlap_out if shared_overlap_out is not None else self._compute_shared_tp8(hidden)
            # Intentional perf/accuracy contract: non-verify prefill keeps BF16 custom-AR
            # when enabled, while speculative verify uses FP32 reduction across TP peers.
            if not is_spec_verify and self._custom_ar_bf16 and routed.dtype == torch.bfloat16:
                ops.deepseek_v41_bf16_add_fp32_inplace(routed, shared)
                reduced_bf16 = _try_custom_ar_bf16(routed)
                if reduced_bf16 is not None:
                    result = reduced_bf16
                else:
                    reduce_moe_ep(routed)
                    result = routed
            else:
                # Round the local combination and shared addition separately, then sum peers in FP32.
                local = routed.add_(shared).float()
                reduce_moe_ep(local)
                result = local.to(hidden.dtype)
            if getattr(self, "_eplb_state", None) is not None:
                from xllm.python_v2.platforms.musa.models.deepseek_v41_eplb import get_eplb_manager

                get_eplb_manager().on_layer_complete(
                    self.layer_id, rows, is_prefill_wide=(not is_spec_verify and rows >= 1024), device=hidden.device
                )
            return result
        if self.cfg.ep_size > 1:
            reduce_moe_ep(routed)
        # The shared expert is replicated. Add it after summing routed experts.
        result = (routed + self._shared_expert(hidden)).to(hidden.dtype)
        if getattr(self, "_eplb_state", None) is not None:
            from xllm.python_v2.platforms.musa.models.deepseek_v41_eplb import get_eplb_manager

            get_eplb_manager().on_layer_complete(
                self.layer_id, rows, is_prefill_wide=(not is_spec_verify and rows >= 1024), device=hidden.device
            )
        return result

    def _reduce_prefill(
        self, routed: torch.Tensor, hidden: torch.Tensor, shard: Dsv41PrefillShard | None
    ) -> torch.Tensor:
        layout = shard or Dsv41PrefillShard(hidden.size(0), self.cfg.tp_rank, self.cfg.tp_size)
        target_rows = layout.width * layout.world
        if routed.size(0) < target_rows:
            routed = torch.nn.functional.pad(routed, (0, 0, 0, target_rows - routed.size(0)))
        elif routed.size(0) > target_rows:
            routed = routed[:target_rows]
        group = distributed.tp_group(routed.device)
        reduced = routed.new_empty((layout.width, routed.size(1)))
        local = layout.select(hidden) if shard is None else hidden
        shared_out: torch.Tensor | None = None
        join_stream: tuple[object, object] | None = None
        if self._prefill_shared_rs_overlap and local.device.type == "musa" and local.size(0) >= 16:
            main_stream = torch.musa.current_stream(local.device)
            side_stream, fork_ev, join_ev = _shared_overlap_context(local.device)
            if side_stream != main_stream:
                fork_ev.record(main_stream)
                side_stream.wait_event(fork_ev)
                local.record_stream(side_stream)
                with torch.musa.stream(side_stream):
                    shared_out = self._shared_expert(local)
                join_ev.record(side_stream)
                join_stream = (main_stream, join_ev)
                if "PREFILL_SHARED_RS_OVERLAP" not in _LOGGED_OVERLAP_MARKERS:
                    _LOGGED_OVERLAP_MARKERS.add("PREFILL_SHARED_RS_OVERLAP")
                    logger.info(f"V41_PY_PREFILL_SHARED_RS_OVERLAP_ACTIVE local_rows={local.size(0)}")
        try:
            torch.distributed.reduce_scatter_tensor(reduced, routed.contiguous(), group=group)
        finally:
            if join_stream is not None:
                main_stream, join_ev = join_stream
                main_stream.wait_event(join_ev)
                if shared_out is not None:
                    shared_out.record_stream(main_stream)
                join_stream = None
        if shared_out is None:
            shared_out = self._shared_expert(local)
        if reduced.device.type == "musa" and reduced.dtype == torch.bfloat16 and shared_out.dtype == torch.bfloat16:
            ops.deepseek_v41_bf16_add_fp32_inplace(reduced, shared_out)
            output = reduced
        else:
            output = (reduced.float() + shared_out.float()).to(hidden.dtype)
        return layout.gather(output) if shard is None else output

    def _route(
        self, hidden: torch.Tensor, input_ids: torch.Tensor, image_token_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vision_bias = self.gate_bias if self.gate_bias_vl is None else self.gate_bias_vl
        normalize = self.cfg.norm_topk_prob
        scale = self.cfg.routed_scaling_factor
        if hidden.shape[0] <= 256 and hidden.shape[1] == 5120:
            if (self.cfg.n_routed_experts, self.experts_per_token) == (384, 6):
                return ops.deepseek_v41_gate_topk6_wmma(
                    hidden, self.gate, self.gate_bias, vision_bias, input_ids, image_token_id, normalize, scale
                )
            if (self.cfg.n_routed_experts, self.experts_per_token) == (128, 3):
                return ops.deepseek_v41_gate_topk3_wmma(
                    hidden, self.gate, self.gate_bias, vision_bias, input_ids, image_token_id, normalize, scale
                )
        if hidden.shape[0] <= 8192:
            logits = ops.deepseek_v4_gate_bf16_fp32(hidden, self.gate, None, "gemm_ops")
            if logits is None:
                raise RuntimeError("DSV4.1 MoE requires the MATE BF16-to-FP32 gate projection")
        else:
            logits = torch.nn.functional.linear(hidden.float(), self.gate.float())
        return ops.deepseek_v41_gate_topk(
            logits, self.gate_bias, self.experts_per_token, normalize, scale, vision_bias, input_ids, image_token_id
        )

    def _forward_padded(
        self, hidden: torch.Tensor, expert_ids: torch.Tensor, route_weights: torch.Tensor, *, output_bf16: bool
    ) -> torch.Tensor:
        if self._is_native_fp4 and hidden.device.type != "musa":
            return self._forward_fp4_cpu_reference(hidden, expert_ids, route_weights, output_bf16=output_bf16)
        down, route_rows, mapped_ids, first_expert = self._forward_decode_raw(hidden, expert_ids)
        return ops.deepseek_v41_w4a8_combine(
            down, mapped_ids, route_rows, route_weights, first_expert, output_bf16
        )

    def _forward_decode_raw(
        self, hidden: torch.Tensor, expert_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        if self._is_native_fp4:
            assert self.expert_gate_up_res is not None and self.expert_gate_up_epi is not None
            assert self.expert_down_res is not None and self.expert_down_epi is not None
            eplb_state = getattr(self, "_eplb_state", None)
            if getattr(self, "_eplb_profile", False) and hidden.device.type == "musa":
                from xllm.python_v2.platforms.musa.models.deepseek_v41_eplb import get_eplb_manager

                get_eplb_manager().record_profile_step(
                    layer_id=self.layer_id,
                    ep_rank=self.cfg.ep_rank,
                    ep_size=self.cfg.ep_size,
                    e_phys=self.experts_per_rank,
                    G=self.cfg.n_routed_experts,
                    expert_ids=expert_ids,
                    is_prefill=False,
                )
            if eplb_state is not None:
                expert_ids = eplb_state.remap_and_count(expert_ids, is_decode=True, do_count=True)
            down_raw, route_rows, mapped_ids, first_e = ops.deepseek_v41_fp4_forward_raw_decode(
                hidden.contiguous(),
                expert_ids.contiguous(),
                self.expert_gate_up,
                self.expert_gate_up_res,
                self.expert_gate_up_epi,
                self.expert_down,
                self.expert_down_res,
                self.expert_down_epi,
                self.first_expert,
                self.swiglu_limit,
                self._fp4_down_input_scale,
                self._fp4_gu_so,
                self._fp4_dn_so,
                self._fp4_mate_dir,
                self._fp4_m32_so,
                self._fp4_blk8,
            )
            marker_key = f"FP4_DEC_RAW_G{self.experts_per_rank}"
            if marker_key not in _LOGGED_OVERLAP_MARKERS:
                _LOGGED_OVERLAP_MARKERS.add(marker_key)
                logger.info(f"V41_PY_FP4_DECODE_RAW_ACTIVE G={self.experts_per_rank} rows={hidden.shape[0]}")
            return down_raw, route_rows, mapped_ids, first_e
        if self._w9z_decode_ragged and self._w9p_blk8:
            rows = hidden.shape[0]
            experts_per_rank = getattr(self, "experts_per_rank", 0)
            w9z_g_ok = (
                experts_per_rank == 48 and self._w9z_decode_min_m <= rows <= self._w9z_decode_max_m
            ) or (self._mk_draft_w9z_ragged and experts_per_rank == 16 and 1 <= rows <= 256)
            if (
                w9z_g_ok
                and self._gate_up_input_scale > 0.0
                and self._down_input_scale > 0.0
                and hidden.dtype == torch.bfloat16
                and hidden.device.type == "musa"
                and hasattr(torch.ops.xllm_ops, "deepseek_v41_w4a8_forward_raw_ragged_decode")
            ):
                down_raw, route_rows, mapped_ids, first_e = ops.deepseek_v41_w4a8_forward_raw_ragged_decode(
                    hidden.contiguous(),
                    expert_ids.contiguous(),
                    self.expert_gate_up,
                    self.expert_gate_up_scale,
                    self.expert_down,
                    self.expert_down_scale,
                    self.first_expert,
                    self._gate_up_input_scale,
                    self._down_input_scale,
                    self.swiglu_limit,
                )
                marker_key = f"W9Z_DEC_RAG_G{experts_per_rank}"
                if marker_key not in _LOGGED_OVERLAP_MARKERS:
                    _LOGGED_OVERLAP_MARKERS.add(marker_key)
                    logger.info(f"V41_PY_W9Z_DECODE_RAGGED_ACTIVE G={experts_per_rank} rows={rows}")
                return down_raw, route_rows, mapped_ids, first_e
        down, route_rows = self._forward_padded_raw(hidden, expert_ids)
        return down, route_rows, expert_ids, self.first_expert

    def _forward_padded_raw(
        self, hidden: torch.Tensor, expert_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dispatched, input_scale, counts, route_rows = ops.deepseek_v41_w4a8_dispatch(
            hidden, expert_ids, self.first_expert, self.experts_per_rank, self._gate_up_input_scale
        )
        fused = None
        if self._w9p_blk8 and self._gate_up_input_scale > 0.0 and self._down_input_scale > 0.0:
            fused = ops.deepseek_v41_w4a8_masked_gemm_swiglu_fp8(
                dispatched,
                input_scale,
                self.expert_gate_up,
                self.expert_gate_up_scale,
                counts,
                self.swiglu_limit,
                self._down_input_scale,
                0,
            )
        if fused is not None:
            activation, activation_scale = fused
        else:
            gate_up = ops.deepseek_v41_w4a8_masked_gemm(
                dispatched,
                input_scale,
                self.expert_gate_up,
                self.expert_gate_up_scale,
                counts,
            )
            activation, activation_scale = ops.deepseek_v41_w4a8_swiglu_quant(
                gate_up, counts, self.swiglu_limit, self._down_input_scale, True
            )
        down = ops.deepseek_v41_w4a8_masked_gemm(
            activation,
            activation_scale,
            self.expert_down,
            self.expert_down_scale,
            counts,
        )
        return down, route_rows

    def forward_fused_mhc(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        image_token_id: int,
        residual: torch.Tensor,
        h_post: torch.Tensor,
        h_comb: torch.Tensor,
        h_pre: torch.Tensor | None,
        norm_w: torch.Tensor | None,
        eps: float,
        *,
        is_spec_verify: bool = False,
        full_prefill_window: bool = False,
        before_ar_join: Callable[[], None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        if hidden.ndim != 2:
            return None
        rows = hidden.shape[0]
        # Query the active C++ custom AR capability before running MoE so
        # disabled, non-fully-connected, mismatched-topology, missing-binding,
        # or slot-overflow calls never execute MoE + shared TP8 twice.
        if (
            not self._fused_w4a8_ar_mhc
            or not (is_spec_verify or full_prefill_window)
            or hidden.dtype != torch.bfloat16
            or (hidden.size(1) % 8) != 0
            or rows <= 0
            or rows > self._shared_max_rows
            or rows > self._fused_w4a8_ar_max_m
            or rows > W4A8_PADDED_MAX_ROWS
            or self._shared_w13_local is None
            or self._shared_w2_local is None
            or not self._weights_ready()
            or rows > fused_w4a8_combine_ar_mhc_max_rows(hidden.size(1))
        ):
            return None
        hidden = hidden.contiguous()
        shared_local: torch.Tensor | None = None
        join_stream: tuple[object, object] | None = None
        if self._shared_overlap and hidden.device.type == "musa":
            main_stream = torch.musa.current_stream(hidden.device)
            side_stream, fork_ev, join_ev = _shared_overlap_context(hidden.device)
            if side_stream != main_stream:
                fork_ev.record(main_stream)
                side_stream.wait_event(fork_ev)
                hidden.record_stream(side_stream)
                with torch.musa.stream(side_stream):
                    shared_local = self._run_shared_tp8(hidden)
                join_ev.record(side_stream)
                join_stream = (main_stream, join_ev)
                if "W5U_SHARED_OVERLAP" not in _LOGGED_OVERLAP_MARKERS:
                    _LOGGED_OVERLAP_MARKERS.add("W5U_SHARED_OVERLAP")
                    logger.info(f"V41_PY_W5U_SHARED_OVERLAP_ACTIVE rows={rows}")
        try:
            route_weights, expert_ids = self._route(hidden, input_ids.reshape(-1), image_token_id)
            down, route_rows, mapped_ids, first_expert = self._forward_decode_raw(hidden, expert_ids)
        finally:
            if join_stream is not None:
                main_stream, join_ev = join_stream
                main_stream.wait_event(join_ev)
                if shared_local is not None:
                    shared_local.record_stream(main_stream)
                join_stream = None
        if shared_local is None:
            shared_local = self._run_shared_tp8(hidden)
        if before_ar_join is not None:
            before_ar_join()
        res = fused_w4a8_combine_ar_mhc(
            down,
            mapped_ids,
            route_rows,
            route_weights,
            first_expert,
            shared_local,
            residual,
            h_post,
            h_comb,
            h_pre,
            norm_w,
            eps,
        )
        if getattr(self, "_eplb_state", None) is not None:
            from xllm.python_v2.platforms.musa.models.deepseek_v41_eplb import get_eplb_manager

            get_eplb_manager().on_layer_complete(
                self.layer_id, rows, is_prefill_wide=False, device=hidden.device
            )
        return res

    def _shared_expert(self, hidden: torch.Tensor) -> torch.Tensor:
        shared_gu_fp8_t = getattr(self, "_shared_gu_fp8_t", None)
        shared_dn_fp8_t = getattr(self, "_shared_dn_fp8_t", None)
        if (
            shared_gu_fp8_t is not None
            and shared_dn_fp8_t is not None
            and hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and getattr(
                self, "_has_rowwise_fp8_pad16", _xllm_op_available("deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
            )
            and getattr(
                self, "_has_swiglu_rowwise_fp8_pad16", _xllm_op_available("deepseek_v41_mk_swiglu_rowwise_fp8_pad16")
            )
        ):
            rows = hidden.size(0)
            if rows == 0:
                return torch.empty_like(hidden)
            xf, xs = ops.deepseek_v41_mk_bf16_to_rowwise_fp8_pad16(hidden)
            gu = torch._scaled_mm(
                xf,
                shared_gu_fp8_t,
                scale_a=xs,
                scale_b=self._shared_gu_col_scale,
                out_dtype=torch.bfloat16,
            )
            af, asc = ops.deepseek_v41_mk_swiglu_rowwise_fp8_pad16(gu, rows, self.swiglu_limit)
            out = torch._scaled_mm(
                af,
                shared_dn_fp8_t,
                scale_a=asc,
                scale_b=self._shared_dn_col_scale,
                out_dtype=torch.bfloat16,
            )
            return out[:rows]
        if self._eager_shared_bf16:
            value = ops.deepseek_v41_block32_qdq(hidden)[0]
            gate = torch.nn.functional.linear(value, self.shared_w1)
            up = torch.nn.functional.linear(value, self.shared_w3)
            mid = ops.deepseek_v4_shared_swiglu_pair(gate, up, self.swiglu_limit, torch.empty_like(gate))
            return torch.nn.functional.linear(ops.deepseek_v41_block32_qdq(mid)[0], self.shared_w2)
        raise RuntimeError("Shared expert FP8 Triton path removed; use eager_shared_bf16=True")


__all__ = [
    "DEFAULT_FP4_DOWN_INPUT_SCALE",
    "DeepseekV41MoE",
    "FP4_WEIGHT_GROUP",
    "W4A8_PADDED_MAX_ROWS",
    "W4A8_RAGGED_MAX_ROWS",
    "W4A8_WEIGHT_GROUP",
    "dequant_mxfp4_weight",
    "factor_fp4_scales_2d",
]
