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

"""DeepSeek-V4.1 Flash on the MUSA python_v2 route.

The model composition lives here; the device kernels stay in the native MUSA
kernel library and are reached through ``torch.ops.xllm_ops`` (see
``ops/deepseek_v41_ops.py``). Python therefore owns config, module structure
and weight loading, never the weight layout or the device streams.
"""

from __future__ import annotations

import ctypes
import gc
import inspect
import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from scripts.logger import logger
from xllm.python_v2.model_executor.forward_context import (
    get_execution_context,
    record_layer_event,
    try_get_execution_context,
)
from xllm.python_v2.platforms.musa.deepseek_v41_comm import (
    prefill_fast_collectives_context,
)
from xllm.python_v2.platforms.musa.deepseek_v41_verify_replay import (
    Dsv41Q6Graphs,
    PreparedEngram,
    UnifiedGraphCommitState,
    fused_attn_ar_mhc_post_norm,
    try_live_graph,
)
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
    DeepseekV41AttentionStep,
    Dsv41PrefillShard,
)
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_tree import Dsv41TreeVerify
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_verify import Dsv41VerifyCacheJournal
from xllm.python_v2.platforms.musa.models.base import PyModelBase, lookup_state_tensor
from xllm.python_v2.platforms.musa.models.deepseek_v41_attention import (
    DeepseekV41Attention,
    build_deepseek_v41_attention_rope,
)
from xllm.python_v2.platforms.musa.models.deepseek_v41_config import (
    BLOCK_SCALE as BLOCK_SCALE,
)
from xllm.python_v2.platforms.musa.models.deepseek_v41_config import (
    MAX_FUSED_MHC_ROWS,
    DeepseekV41Config,
    default_sqmma_max_m,
    merge_text_config,
    parse_bool_env,
    parse_positive_int_env,
)
from xllm.python_v2.platforms.musa.models.deepseek_v41_config import (
    build_rope_table as build_rope_table,
)
from xllm.python_v2.platforms.musa.models.deepseek_v41_engram import DeepseekV41Engram
from xllm.python_v2.platforms.musa.models.deepseek_v41_moe import (
    W4A8_PADDED_MAX_ROWS,
    W4A8_RAGGED_MAX_ROWS,
    DeepseekV41MoE,
)
from xllm.python_v2.platforms.musa.models.deepseek_v41_moe import (
    W4A8_WEIGHT_GROUP as W4A8_WEIGHT_GROUP,
)
from xllm.python_v2.platforms.musa.models.deepseek_v41_vision import DeepseekV41Vision, DeepseekV41VisionConfig
from xllm.python_v2.platforms.musa.models.multimodal import (
    EncoderOutputs,
    EncoderTokenCounts,
    MultimodalData,
    MultimodalInputs,
    merge_multimodal_embeddings,
)
from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.ops.linear import ColumnParallelLinear
from xllm.python_v2.platforms.musa.ops.normalization import RMSNorm

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict

    from xllm.python_v2.model_executor.model_input import ModelInput

_MHC_META_OVERLAP_STREAMS: dict[int | None, tuple[object, object, object]] = {}
_LOGGED_OVERLAP_MARKERS: set[str] = set()


_MUSA_STREAM_HAS_PRIORITY: bool | None = None
_MUSA_EVENT_HAS_DEVICE: bool | None = None


class _MegaMhcRuntime:
    """Thin ctypes wrapper for libmegamhc.so fused mHC post + RMSNorm + next-mHC meta."""

    def __init__(self, so_path: str) -> None:
        lib = ctypes.CDLL(so_path)
        self._lib = lib
        self.so_path = so_path
        self._prepare_weights = lib.megamhc_prepare_weights
        self._prepare_weights.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self._prepare_weights.restype = ctypes.c_int
        self._forward = lib.megamhc_forward
        self._forward.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        self._forward.restype = ctypes.c_int
        self._forward_prepacked = lib.megamhc_forward_prepacked
        self._forward_prepacked.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._forward_prepacked.restype = ctypes.c_int
        self._packed_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._scratch: dict[tuple[int, int], tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_packed(self, fn_fp32: torch.Tensor, raw_stream: int) -> torch.Tensor | None:
        dev_idx = 0 if fn_fp32.device.index is None else int(fn_fp32.device.index)
        key = (dev_idx, int(fn_fp32.data_ptr()))
        cached = self._packed_cache.get(key)
        if cached is not None and cached[0] is fn_fp32:
            return cached[1]
        packed = torch.empty((3, 24, 20480), dtype=torch.bfloat16, device=fn_fp32.device)
        rc = self._prepare_weights(
            ctypes.c_void_p(int(fn_fp32.data_ptr())),
            ctypes.c_void_p(int(packed.data_ptr())),
            ctypes.c_void_p(raw_stream),
        )
        if rc != 0:
            logger.warning(f"megamhc_prepare_weights failed rc={rc}; falling back")
            return None
        self._packed_cache[key] = (fn_fp32, packed)
        return packed

    def _get_scratch(
        self, device: torch.device, raw_stream: int, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev_idx = 0 if device.index is None else int(device.index)
        key = (dev_idx, raw_stream)
        entry = self._scratch.get(key)
        if entry is None or rows > entry[0]:
            cap = max(rows, 2048)
            s14 = torch.empty((cap, 5120), dtype=torch.bfloat16, device=device)
            s15 = torch.empty((cap, 20, 2), dtype=torch.float32, device=device)
            s16 = torch.empty((20, cap, 24), dtype=torch.float32, device=device)
            entry = (cap, s14, s15, s16)
            self._scratch[key] = entry
        return entry[1], entry[2], entry[3]

    def try_forward(
        self,
        value: torch.Tensor,
        residual: torch.Tensor,
        pre: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        next_fn: torch.Tensor,
        next_scale: torch.Tensor,
        next_base: torch.Tensor,
        norm_weight: torch.Tensor,
        hc_rms_eps: float,
        norm_eps: float,
        sinkhorn_iters: int,
        sinkhorn_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        rows = int(value.size(0))
        if (
            rows < 1
            or rows > 65535
            or value.device.type != "musa"
            or value.dtype != torch.bfloat16
            or residual.dtype != torch.bfloat16
            or norm_weight.dtype != torch.bfloat16
            or value.shape != (rows, 5120)
            or residual.shape != (rows, 4, 5120)
            or next_fn.shape != (24, 20480)
            or next_fn.dtype != torch.float32
            or sinkhorn_iters != 20
            or abs(sinkhorn_eps - 1e-6) >= 1e-9
        ):
            return None
        is_cap = getattr(torch.musa, "is_current_stream_capturing", None)
        if callable(is_cap) and is_cap():
            return None
        stream_obj = torch.musa.current_stream(value.device)
        raw_stream = getattr(stream_obj, "musa_stream", None)
        if raw_stream is None:
            return None
        raw_stream_i = int(raw_stream)
        x = value if value.is_contiguous() else value.contiguous()
        res = residual if residual.is_contiguous() else residual.contiguous()
        pre_c = pre if pre.is_contiguous() else pre.contiguous()
        post_c = post if post.is_contiguous() else post.contiguous()
        comb_c = comb if comb.is_contiguous() else comb.contiguous()
        fn_c = next_fn if next_fn.is_contiguous() else next_fn.contiguous()
        sc_c = next_scale if next_scale.is_contiguous() else next_scale.contiguous()
        bs_c = next_base if next_base.is_contiguous() else next_base.contiguous()
        nw_c = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()

        new_res = torch.empty((rows, 4, 5120), dtype=torch.bfloat16, device=x.device)
        y = torch.empty((rows, 5120), dtype=torch.bfloat16, device=x.device)
        new_pre = torch.empty((rows, 4), dtype=torch.float32, device=x.device)
        new_post = torch.empty((rows, 4), dtype=torch.float32, device=x.device)
        new_comb = torch.empty((rows, 4, 4), dtype=torch.float32, device=x.device)
        s14, s15, s16 = self._get_scratch(x.device, raw_stream_i, rows)

        args = (ctypes.c_void_p * 17)(
            int(x.data_ptr()),
            int(res.data_ptr()),
            int(pre_c.data_ptr()),
            int(post_c.data_ptr()),
            int(comb_c.data_ptr()),
            int(fn_c.data_ptr()),
            int(sc_c.data_ptr()),
            int(bs_c.data_ptr()),
            int(nw_c.data_ptr()),
            int(new_res.data_ptr()),
            int(y.data_ptr()),
            int(new_pre.data_ptr()),
            int(new_post.data_ptr()),
            int(new_comb.data_ptr()),
            int(s14.data_ptr()),
            int(s15.data_ptr()),
            int(s16.data_ptr()),
        )
        if rows > 32:
            packed = self._get_packed(fn_c, raw_stream_i)
            if packed is None:
                return None
            rc = self._forward_prepacked(
                args,
                rows,
                float(hc_rms_eps),
                float(norm_eps),
                ctypes.c_void_p(raw_stream_i),
                ctypes.c_void_p(int(packed.data_ptr())),
            )
        else:
            rc = self._forward(
                args,
                rows,
                float(hc_rms_eps),
                float(norm_eps),
                ctypes.c_void_p(raw_stream_i),
            )
        if rc != 0:
            logger.warning(f"megamhc_forward failed rc={rc} rows={rows}; falling back")
            return None
        if "MEGAMHC_ACTIVE" not in _LOGGED_OVERLAP_MARKERS:
            _LOGGED_OVERLAP_MARKERS.add("MEGAMHC_ACTIVE")
            logger.info(f"V41_PY_MEGAMHC_ACTIVE rows={rows} so={self.so_path}")
        return new_res, y, new_pre, new_post, new_comb


_MEGAMHC_CACHE: dict[str, _MegaMhcRuntime | None] = {}


def _resolve_megamhc_runtime(library_path: str) -> _MegaMhcRuntime | None:
    if not parse_bool_env("XLLM_DSV41_MEGAMHC", True):
        return None
    candidates: list[Path] = []
    explicit = os.getenv("XLLM_DSV41_MEGAMHC_SO", "").strip()
    if explicit:
        candidates.append(Path(explicit))
    for env_name in ("XLLM_DSV41_OPS_DIR", "XLLM_DSV41_FP4_MATE_DIR", "XLLM_DSV41_MATE_MHC_DIR", "XLLM_DSV41_PREFILL_RAGGED_S4FP8_DIR"):
        val = os.getenv(env_name, "").strip()
        if val:
            base = Path(val)
            candidates.append(base / "custom_kernels" / "megamhc" / "libmegamhc.so")
            candidates.append(base.parent / "custom_kernels" / "megamhc" / "libmegamhc.so")
    if library_path:
        lib_p = Path(library_path)
        candidates.append(lib_p.parent / "custom_kernels" / "megamhc" / "libmegamhc.so")
        candidates.append(lib_p.parent.parent / "custom_kernels" / "megamhc" / "libmegamhc.so")
    so_path = ""
    for cand in candidates:
        if cand.is_file():
            so_path = str(cand)
            break
    if not so_path:
        return None
    if so_path in _MEGAMHC_CACHE:
        return _MEGAMHC_CACHE[so_path]
    try:
        rt = _MegaMhcRuntime(so_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Failed to load MegaMHC from {so_path}: {exc}")
        _MEGAMHC_CACHE[so_path] = None
        return None
    _MEGAMHC_CACHE[so_path] = rt
    return rt


def mhc_meta_overlap_context(device: torch.device) -> tuple[object, object, object]:
    global _MUSA_STREAM_HAS_PRIORITY, _MUSA_EVENT_HAS_DEVICE
    key = device.index
    entry = _MHC_META_OVERLAP_STREAMS.get(key)
    if entry is None:
        if _MUSA_STREAM_HAS_PRIORITY is None:
            _MUSA_STREAM_HAS_PRIORITY = "priority" in inspect.signature(torch.musa.Stream).parameters
        if _MUSA_EVENT_HAS_DEVICE is None:
            _MUSA_EVENT_HAS_DEVICE = "device" in inspect.signature(torch.musa.Event).parameters
        with torch.musa.device(device):
            side = (
                torch.musa.Stream(device=device, priority=-1)
                if _MUSA_STREAM_HAS_PRIORITY
                else torch.musa.Stream(device=device)
            )
            ev1 = torch.musa.Event(device=device) if _MUSA_EVENT_HAS_DEVICE else torch.musa.Event()
            ev2 = torch.musa.Event(device=device) if _MUSA_EVENT_HAS_DEVICE else torch.musa.Event()
        entry = (side, ev1, ev2)
        _MHC_META_OVERLAP_STREAMS[key] = entry
    return entry


class _Dsv41ParallelEmbedding(nn.Module):
    """Hidden-sharded (dim=1) embedding with graph-safe IPC AllGather for small decode rows."""

    def __init__(
        self,
        num_embeddings: int,
        hidden_size: int,
        tp_size: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        effective_tp = tp_size if tp_size > 1 and hidden_size % tp_size == 0 else 1
        self.hidden_size = hidden_size
        self.tp_size = effective_tp
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, hidden_size // effective_tp, dtype=dtype, device=device),
            requires_grad=False,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = torch.nn.functional.embedding(input_ids, self.weight)
        if self.tp_size <= 1:
            return out
        if out.numel() == 0:
            return out.new_empty((*out.shape[:-1], self.hidden_size))
        if out.ndim == 2 and out.size(0) > 0:
            gathered = distributed.try_ipc_allgather(out, world_size=self.tp_size)
            if gathered is not None:
                return gathered.transpose(0, 1).reshape(out.size(0), self.hidden_size).contiguous()
            if out.device.type == "musa":
                group = distributed.tp_group(out.device)
                if group.size() != self.tp_size:
                    raise ValueError("Tensor-parallel group size mismatch")
                gathered_buf = out.new_empty((self.tp_size, out.size(0), out.size(1)))
                torch.distributed.all_gather_into_tensor(gathered_buf, out.contiguous(), group=group)
                return gathered_buf.transpose(0, 1).reshape(out.size(0), self.hidden_size).contiguous()
        return distributed.tp_all_gather(out, dim=-1, world_size=self.tp_size)


__all__ = [
    "DeepseekV41Attention",
    "DeepseekV41Config",
    "DeepseekV41DecoderLayer",
    "DeepseekV41ForCausalLM",
    "DeepseekV41Model",
    "DeepseekV41MoE",
    "merge_text_config",
    "mhc_meta_overlap_context",
]



def _collapse_hc(residual: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    if residual.device.type == "musa":
        return ops.deepseek_v4_hc_pre_combine(residual.contiguous(), pre.contiguous(), None)
    return (residual.float() * pre.unsqueeze(-1)).sum(dim=1).to(residual.dtype)


def _combine_hc(value: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    if residual.device.type == "musa":
        return ops.deepseek_v4_hc_post(value.contiguous(), residual.contiguous(), post, comb, None)
    mixed = torch.einsum("rkj,rkd->rjd", comb, residual.float())
    return (mixed + value.float().unsqueeze(1) * post.unsqueeze(-1)).to(residual.dtype)


class DeepseekV41DecoderLayer(nn.Module):
    """DSV4.1 attention and MoE, with a carried hyper-connection mix."""

    _use_fused_ar_mhc: bool = False
    _fused_ar_max_m: int = 0
    _cross_layer_norm: bool = False
    _mhc_meta_overlap: bool = False
    _bf16_prefill: bool = False
    _tail_meta: bool = False
    _mhc_bf16_prefill_opt: bool = False
    _tail_fast_mhc_max_rows: int = 128
    _megamhc: _MegaMhcRuntime | None = None

    def __init__(
        self,
        cfg: DeepseekV41Config,
        layer_id: int,
        dtype: torch.dtype,
        device: torch.device,
        library_path: str,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.cfg = cfg
        self.input_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.attention = DeepseekV41Attention(cfg, layer_id, dtype, device, library_path)
        self.ffn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        # Hyper-connection tensors, FP32 in the checkpoint: one (fn, scale, base)
        # triple for the attention side and one for the FFN side.
        hc_rows = cfg.hc_mult * (cfg.hc_mult + 2)
        self._wmma_max_rows = 0
        self._wmma_splits = 64
        if (
            dtype == torch.bfloat16
            and device.type == "musa"
            and cfg.hc_mult == 4
            and cfg.hidden_size * cfg.hc_mult % 32 == 0
        ):
            self._wmma_max_rows = MAX_FUSED_MHC_ROWS
            self._wmma_splits = 16
        prefill_meta = (
            dtype == torch.bfloat16
            and device.type == "musa"
            and cfg.hc_mult == 4
            and cfg.tp_size == 8
        )
        self._fast_prefill_post = (
            dtype == torch.bfloat16
            and device.type == "musa"
            and cfg.hc_mult == 4
            and cfg.hidden_size % 8 == 0
        )
        last_source = max(cfg.kv_source_layer_ids, default=-1)
        self._bf16_prefill = prefill_meta and layer_id <= last_source
        self._tail_meta = (
            prefill_meta
            and 0 <= last_source < layer_id
            and cfg.window_size == 128
        )
        self._tail_norm = (
            self._tail_meta
            and self._fast_prefill_post
            and cfg.hidden_size == 5120
        )
        self._tail_fast_mhc_max_rows = 1024
        self._mhc_bf16_prefill_opt = parse_bool_env("XLLM_DSV41_PYV2_MHC_BF16_PREFILL", True)
        self._mhc_directory = ""
        if self._bf16_prefill or self._tail_meta:
            self._mhc_directory = os.getenv("XLLM_DSV41_MATE_MHC_DIR", "")
        for part in ("attn", "ffn"):
            self.register_buffer(f"hc_{part}_wmma", None, persistent=False)
            self.register_buffer(f"hc_{part}_bf16", None, persistent=False)
            self.register_parameter(
                f"hc_{part}_fn",
                nn.Parameter(torch.empty(hc_rows, cfg.hidden_size * cfg.hc_mult, dtype=torch.float32, device=device)),
            )
            self.register_parameter(
                f"hc_{part}_scale", nn.Parameter(torch.empty(3, dtype=torch.float32, device=device))
            )
            self.register_parameter(
                f"hc_{part}_base", nn.Parameter(torch.empty(hc_rows, dtype=torch.float32, device=device))
            )
        if not cfg.is_moe_layer(layer_id):
            raise NotImplementedError(f"layer {layer_id} is dense; DSV4.1 requires a sparse MoE on every layer")
        eager_shared_bf16 = device.type == "musa"
        self.moe = DeepseekV41MoE(
            cfg, layer_id, dtype, device, strided_experts=True, eager_shared_bf16=eager_shared_bf16
        )
        self._use_fused_ar_mhc = (
            device.type == "musa"
            and cfg.tp_size == 8
            and cfg.ep_size == 8
        )
        self._fused_ar_max_m = MAX_FUSED_MHC_ROWS
        self._cross_layer_norm = self._use_fused_ar_mhc
        self._mhc_meta_overlap = device.type == "musa"
        self._megamhc = (
            _resolve_megamhc_runtime(library_path)
            if (device.type == "musa" and dtype == torch.bfloat16 and cfg.hc_mult == 4 and cfg.hidden_size == 5120)
            else None
        )

    def _post(
        self, value: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor, local_prefill: bool
    ) -> torch.Tensor:
        # Small shards and the gathered tail use the same BF16 residual update.
        # Keep the fast-post cap at 128 rows (matching donor combine()), so wider
        # early partitioned shards stay on the FP32 _combine_hc path.
        if local_prefill and self._fast_prefill_post and 0 < residual.size(0) <= 128:
            return ops.deepseek_v41_mhc_post_fast(value, residual, post, comb)
        return _combine_hc(value, residual, post, comb)

    def _can_use_bf16_rms_meta(
        self,
        flat: torch.Tensor,
        bf16_weight: torch.Tensor | None,
        scale: torch.Tensor,
        base: torch.Tensor,
    ) -> bool:
        return (
            bf16_weight is not None
            and flat.device.type == "musa"
            and flat.dtype == torch.bfloat16
            and flat.ndim == 2
            and flat.size(0) > 0
            and flat.size(1) % 8 == 0
            and flat.data_ptr() % 16 == 0
            and self.cfg.hc_mult == 4
            and self.cfg.tp_size == 8
            and bf16_weight.device == flat.device
            and bf16_weight.dtype == torch.bfloat16
            and bf16_weight.ndim == 2
            and bf16_weight.shape == (24, flat.size(1))
            and scale.device == flat.device
            and scale.dtype == torch.float32
            and scale.ndim == 1
            and scale.size(0) == 3
            and base.device == flat.device
            and base.dtype == torch.float32
            and base.ndim == 1
            and base.size(0) == 24
        )

    def _try_bf16_rms_meta(
        self,
        flat: torch.Tensor,
        bf16_weight: torch.Tensor | None,
        scale: torch.Tensor,
        base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if not self._can_use_bf16_rms_meta(flat, bf16_weight, scale, base):
            return None
        assert bf16_weight is not None
        with torch.amp.autocast(device_type=flat.device.type, enabled=False):
            raw = torch.nn.functional.linear(flat, bf16_weight)
        if (
            raw.ndim != 2
            or raw.shape != (flat.size(0), 24)
            or raw.dtype != torch.bfloat16
            or raw.device != flat.device
        ):
            return None
        return ops.deepseek_v41_mhc_bf16_rms_meta(
            flat, raw, scale, base, self.cfg.rms_norm_eps, self.cfg.hc_sinkhorn_iters, self.cfg.hc_eps
        )

    def _hc_metadata(
        self,
        residual: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        bf16_weight: torch.Tensor | None = None,
        *,
        partitioned: bool = False,
        is_spec_verify: bool = False,
        wmma_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if wmma_weight is not None:
            return ops.deepseek_v41_mhc_prenorm_native(
                residual.flatten(1),
                wmma_weight,
                scale,
                base,
                self.cfg.rms_norm_eps,
                self.cfg.hc_sinkhorn_iters,
                self.cfg.hc_eps,
                self._wmma_splits,
            )
        # Match the per-rank row count used by early partitioned prefill.
        local_rows = residual.size(0) if partitioned else (residual.size(0) + self.cfg.tp_size - 1) // self.cfg.tp_size
        tried_legacy_bf16 = False
        if not self._tail_meta and bf16_weight is not None and 512 <= local_rows <= 4096:
            tried_legacy_bf16 = True
            flat = residual.flatten(1).contiguous()
            if flat.device.type == "musa" and flat.data_ptr() % 16 != 0:
                flat = flat.clone()
            bf16_out = self._try_bf16_rms_meta(flat, bf16_weight, scale, base)
            if bf16_out is not None:
                return bf16_out
        # The bounded replay window (and short unpartitioned prefill) stays on every rank.
        full_window_cap = self._tail_fast_mhc_max_rows if self._tail_meta else 128
        full_window = not is_spec_verify and not partitioned and 0 < residual.size(0) <= full_window_cap
        if self._mhc_directory and ((partitioned and 8 < local_rows < 512) or full_window):
            return ops.deepseek_v41_mhc_prenorm_meta(
                residual.flatten(1).contiguous(),
                weight,
                scale,
                base,
                self._mhc_directory,
                self.cfg.rms_norm_eps,
                self.cfg.hc_sinkhorn_iters,
                self.cfg.hc_eps,
            )
        if (
            self._mhc_bf16_prefill_opt
            and not tried_legacy_bf16
            and not is_spec_verify
            and not partitioned
            and (self._bf16_prefill or self._tail_meta)
            and bf16_weight is not None
            and residual.size(0) > full_window_cap
        ):
            flat = residual.flatten(1).contiguous()
            bf16_out = self._try_bf16_rms_meta(flat, bf16_weight, scale, base)
            if bf16_out is not None:
                if "MHC_BF16_PREFILL" not in _LOGGED_OVERLAP_MARKERS:
                    _LOGGED_OVERLAP_MARKERS.add("MHC_BF16_PREFILL")
                    logger.info(
                        f"V41_PY_MHC_BF16_PREFILL_ACTIVE layer={self.layer_id} "
                        f"rows={residual.size(0)} partitioned={partitioned} tail={self._tail_meta}"
                    )
                return bf16_out
        flat = residual.flatten(1).float()
        norm = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + self.cfg.rms_norm_eps)
        with torch.amp.autocast(device_type=flat.device.type, enabled=False):
            mixes = torch.nn.functional.linear(flat, weight) * norm
        count, eps = self.cfg.hc_mult, self.cfg.hc_eps
        if residual.device.type == "musa":
            return ops.deepseek_v4_hc_pre_metadata(mixes, scale, base, count, self.cfg.hc_sinkhorn_iters, eps)
        pre, post, matrix = mixes.split((count, count, count * count), dim=-1)
        pre_base, post_base, matrix_base = base.split((count, count, count * count))
        pre = torch.sigmoid(pre * scale[0] + pre_base) + eps
        post = 2 * torch.sigmoid(post * scale[1] + post_base)
        comb = torch.softmax((matrix * scale[2] + matrix_base).reshape(-1, count, count), dim=-1) + eps
        comb = comb / (comb.sum(dim=1, keepdim=True) + eps)
        for _ in range(self.cfg.hc_sinkhorn_iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
            comb = comb / (comb.sum(dim=1, keepdim=True) + eps)
        return pre, post, comb

    def forward(
        self,
        hidden: torch.Tensor,
        carried_pre: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        state: DeepseekV41AttentionStep,
        image_token_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        next_hidden, ffn_pre, _ = self._forward_layer(
            hidden, carried_pre, input_ids, positions, rope_table, state, image_token_id
        )
        return next_hidden, ffn_pre

    def _forward_layer(
        self,
        hidden: torch.Tensor,
        carried_pre: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        state: DeepseekV41AttentionStep,
        image_token_id: int,
        *,
        precomputed_input_norm: torch.Tensor | None = None,
        precomputed_attn_meta: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        next_norm_spec: tuple[torch.Tensor, float] | None = None,
        next_mega_spec: tuple[torch.Tensor, float, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        next_meta_out: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
        prepublished_source_kv: tuple[torch.Tensor, int, int] | None = None,
        last_row_only: bool = False,
        selected_rows: torch.Tensor | None = None,
        record_after_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        use_wmma = state.is_spec_verify and 0 < hidden.size(0) <= self._wmma_max_rows
        attn_meta_join: tuple[object, object] | None = None
        if precomputed_attn_meta is not None:
            attn_pre, attn_post, attn_comb = precomputed_attn_meta
        else:
            if self._mhc_meta_overlap and state.is_spec_verify and state.shard is None and hidden.device.type == "musa":
                main_stream = torch.musa.current_stream(hidden.device)
                mhc_side, mhc_fork, mhc_join = mhc_meta_overlap_context(hidden.device)
                if mhc_side != main_stream:
                    hidden_c = hidden.contiguous()
                    mhc_fork.record(main_stream)
                    mhc_side.wait_event(mhc_fork)
                    hidden_c.record_stream(mhc_side)
                    with torch.musa.stream(mhc_side):
                        attn_pre, attn_post, attn_comb = self._hc_metadata(
                            hidden_c,
                            self.hc_attn_fn,
                            self.hc_attn_scale,
                            self.hc_attn_base,
                            self.hc_attn_bf16,
                            partitioned=False,
                            is_spec_verify=True,
                            wmma_weight=self.hc_attn_wmma if use_wmma else None,
                        )
                    mhc_join.record(mhc_side)
                    attn_meta_join = (main_stream, mhc_join)
                    hidden = hidden_c
                    if "MHC_META_OVERLAP" not in _LOGGED_OVERLAP_MARKERS:
                        _LOGGED_OVERLAP_MARKERS.add("MHC_META_OVERLAP")
                        logger.info(f"V41_PY_MHC_META_OVERLAP_ACTIVE rows={hidden.size(0)}")
            if attn_meta_join is None:
                attn_pre, attn_post, attn_comb = self._hc_metadata(
                    hidden, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self.hc_attn_bf16,
                    partitioned=state.shard is not None,
                    is_spec_verify=state.is_spec_verify,
                    wmma_weight=self.hc_attn_wmma if use_wmma else None,
                )
        # The last source has already gathered the full window on each rank.
        full_window = (
            self._tail_norm
            and not state.is_spec_verify
            and state.shard is None
            and sum(state.query_lengths) == hidden.size(0)
            and 0 < hidden.size(0) <= self._tail_fast_mhc_max_rows
        )
        can_shard_fused_norm = (
            state.shard is not None
            and not state.is_spec_verify
            and self._fast_prefill_post
            and self.cfg.hidden_size == 5120
            and 0 < hidden.size(0) <= 1024
        )
        if precomputed_input_norm is not None:
            local = precomputed_input_norm
        elif full_window or can_shard_fused_norm or (
            self._use_fused_ar_mhc
            and state.is_spec_verify
            and state.shard is None
            and hidden.size(0) <= self._fused_ar_max_m
        ):
            local = ops.deepseek_v41_mhc_pre_norm(hidden, carried_pre, self.input_norm.weight, self.input_norm.eps)
        else:
            collapsed = _collapse_hc(hidden, carried_pre)
            local = self.input_norm(collapsed)
        try_fuse_attn = (
            self._use_fused_ar_mhc
            and state.is_spec_verify
            and state.shard is None
            and hidden.size(0) <= self._fused_ar_max_m
            and self.attention.can_skip_tp8_allreduce(state, hidden.size(0))
        )
        if prepublished_source_kv is not None:
            attended = self.attention(
                local,
                positions,
                rope_table,
                state=state,
                skip_tp8_allreduce=try_fuse_attn,
                prepublished_source_kv=prepublished_source_kv,
            )
        else:
            attended = self.attention(local, positions, rope_table, state=state, skip_tp8_allreduce=try_fuse_attn)
        if record_after_attn:
            record_layer_event(self.layer_id)
        if attn_meta_join is not None:
            main_stream, mhc_join = attn_meta_join
            main_stream.wait_event(mhc_join)
            attn_pre.record_stream(main_stream)
            attn_post.record_stream(main_stream)
            attn_comb.record_stream(main_stream)
        if selected_rows is not None:
            orig_rows = hidden.size(0)
            attended = attended.index_select(0, selected_rows).contiguous()
            hidden = hidden.index_select(0, selected_rows).contiguous()
            attn_pre = attn_pre.index_select(0, selected_rows).contiguous()
            attn_post = attn_post.index_select(0, selected_rows).contiguous()
            attn_comb = attn_comb.index_select(0, selected_rows).contiguous()
            if input_ids.numel() == orig_rows:
                input_ids = input_ids.reshape(-1).index_select(0, selected_rows).contiguous()
            if "MK_LATE_L39_LAST1_MULTI" not in _LOGGED_OVERLAP_MARKERS:
                _LOGGED_OVERLAP_MARKERS.add("MK_LATE_L39_LAST1_MULTI")
                logger.info(
                    f"V41_PY_MK_LATE_L39_LAST1_MULTI_ACTIVE orig_rows={orig_rows} selected={selected_rows.numel()}"
                )
        elif last_row_only and hidden.size(0) > 1:
            orig_rows = hidden.size(0)
            attended = attended[-1:].contiguous()
            hidden = hidden[-1:].contiguous()
            attn_pre = attn_pre[-1:].contiguous()
            attn_post = attn_post[-1:].contiguous()
            attn_comb = attn_comb[-1:].contiguous()
            if input_ids.numel() >= 1:
                input_ids = input_ids.reshape(-1)[-1:].contiguous()
            if "MK_LATE_L39_LAST1" not in _LOGGED_OVERLAP_MARKERS:
                _LOGGED_OVERLAP_MARKERS.add("MK_LATE_L39_LAST1")
                logger.info(f"V41_PY_MK_LATE_L39_LAST1_ACTIVE orig_rows={orig_rows}")
        ffn_local_fp8: torch.Tensor | None = None
        ffn_local_fp8_scale: float | None = None
        ffn_meta_precomputed = False
        fp8_scale: float | None = None
        if not try_fuse_attn and not full_window and state.shard is not None:
            can_fuse_norm_fp8 = (
                hidden.size(0) > 0
                and hidden.dtype == torch.bfloat16
                and self.ffn_norm.weight.dtype == torch.bfloat16
                and (hidden.size(2) % 8) == 0
                and hidden.size(2) <= 32768
                and hasattr(torch.ops.xllm_ops, "rms_norm_quant_fp8_static")
            )
            fp8_scale_fn = getattr(self.moe, "partitioned_prefill_fp8_scale", None) if can_fuse_norm_fp8 else None
            fp8_scale = fp8_scale_fn(state.shard, hidden.device) if fp8_scale_fn is not None else None
        megamhc = getattr(self, "_megamhc", None)
        megamhc_mid = None
        if (
            megamhc is not None
            and not try_fuse_attn
            and not state.is_spec_verify
            and not last_row_only
            and selected_rows is None
            and fp8_scale is None
        ):
            megamhc_mid = megamhc.try_forward(
                attended,
                hidden,
                attn_pre,
                attn_post,
                attn_comb,
                self.hc_ffn_fn,
                self.hc_ffn_scale,
                self.hc_ffn_base,
                self.ffn_norm.weight,
                self.cfg.rms_norm_eps,
                self.ffn_norm.eps,
                self.cfg.hc_sinkhorn_iters,
                self.cfg.hc_eps,
            )
        if megamhc_mid is not None:
            hidden, ffn_input, ffn_pre, ffn_post, ffn_comb = megamhc_mid
            ffn_meta_precomputed = True
        elif try_fuse_attn:
            fused_mid = fused_attn_ar_mhc_post_norm(
                attended, hidden, attn_post, attn_comb, attn_pre, self.ffn_norm.weight, self.ffn_norm.eps
            )
            if fused_mid is not None:
                hidden, maybe_ffn = fused_mid
                ffn_input = maybe_ffn if maybe_ffn is not None else self.ffn_norm(_collapse_hc(hidden, attn_pre))
            else:
                reduced = attended.float()
                distributed.tp_all_reduce(reduced)
                attended = reduced.to(attended.dtype)
                hidden = self._post(attended, hidden, attn_post, attn_comb, False)
                ffn_input = self.ffn_norm(_collapse_hc(hidden, attn_pre))
        elif full_window or (can_shard_fused_norm and fp8_scale is None and not last_row_only and selected_rows is None):
            hidden, ffn_input = ops.deepseek_v41_mhc_post_norm(
                attended, hidden, attn_post, attn_comb, attn_pre, self.ffn_norm.weight, self.ffn_norm.eps
            )
        else:
            hidden = self._post(attended, hidden, attn_post, attn_comb, state.shard is not None)
            collapsed = _collapse_hc(hidden, attn_pre)
            if fp8_scale is not None:
                collapsed_c = collapsed if collapsed.is_contiguous() else collapsed.contiguous()
                ffn_input = torch.empty_like(collapsed_c)
                ffn_local_fp8 = torch.empty(collapsed_c.shape, dtype=torch.uint8, device=collapsed_c.device)
                ffn_local_fp8_scale = fp8_scale
                ops.rms_norm_quant_fp8_static(
                    ffn_input, ffn_local_fp8, collapsed_c, self.ffn_norm.weight, self.ffn_norm.eps, fp8_scale
                )
            else:
                ffn_input = self.ffn_norm(collapsed)
        ffn_meta_joined = True
        ffn_meta_join_ctx: tuple[object, object] | None = None
        if not ffn_meta_precomputed:
            if (
                self._mhc_meta_overlap
                and self._use_fused_ar_mhc
                and state.is_spec_verify
                and state.shard is None
                and hidden.device.type == "musa"
            ):
                main_stream = torch.musa.current_stream(hidden.device)
                mhc_side, mhc_fork, mhc_join = mhc_meta_overlap_context(hidden.device)
                if mhc_side != main_stream:
                    hidden_c = hidden.contiguous()
                    mhc_fork.record(main_stream)
                    mhc_side.wait_event(mhc_fork)
                    hidden_c.record_stream(mhc_side)
                    with torch.musa.stream(mhc_side):
                        ffn_pre, ffn_post, ffn_comb = self._hc_metadata(
                            hidden_c,
                            self.hc_ffn_fn,
                            self.hc_ffn_scale,
                            self.hc_ffn_base,
                            self.hc_ffn_bf16,
                            partitioned=False,
                            is_spec_verify=True,
                            wmma_weight=self.hc_ffn_wmma if use_wmma else None,
                        )
                    mhc_join.record(mhc_side)
                    ffn_meta_join_ctx = (main_stream, mhc_join)
                    ffn_meta_joined = False
                    hidden = hidden_c
            if ffn_meta_join_ctx is None:
                ffn_pre, ffn_post, ffn_comb = self._hc_metadata(
                    hidden, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self.hc_ffn_bf16,
                    partitioned=state.shard is not None,
                    is_spec_verify=state.is_spec_verify,
                    wmma_weight=self.hc_ffn_wmma if use_wmma else None,
                )

        def _join_ffn_meta() -> None:
            nonlocal ffn_meta_joined
            if not ffn_meta_joined and ffn_meta_join_ctx is not None:
                ms, ev = ffn_meta_join_ctx
                ms.wait_event(ev)
                ffn_pre.record_stream(ms)
                ffn_post.record_stream(ms)
                ffn_comb.record_stream(ms)
                ffn_meta_joined = True

        if self._use_fused_ar_mhc and state.is_spec_verify and state.shard is None:
            if self._cross_layer_norm and next_norm_spec is not None:
                next_h_pre: torch.Tensor | None = ffn_pre
                next_nw: torch.Tensor | None = next_norm_spec[0]
                next_eps = next_norm_spec[1]
            else:
                next_h_pre = None
                next_nw = None
                next_eps = self.cfg.rms_norm_eps
            fused_tail = self.moe.forward_fused_mhc(
                ffn_input,
                input_ids,
                image_token_id,
                hidden,
                ffn_post,
                ffn_comb,
                next_h_pre,
                next_nw,
                next_eps,
                is_spec_verify=True,
                full_prefill_window=full_window,
                before_ar_join=_join_ffn_meta,
            )
            if fused_tail is not None:
                next_hidden, next_norm = fused_tail
                return next_hidden, ffn_pre, next_norm
        eff_full_window = full_window or (prepublished_source_kv is not None)
        routed = self.moe(
            ffn_input,
            input_ids,
            image_token_id,
            shard=state.shard,
            is_spec_verify=state.is_spec_verify,
            full_prefill_window=eff_full_window,
            local_fp8=ffn_local_fp8,
            local_fp8_scale=ffn_local_fp8_scale,
        )
        _join_ffn_meta()
        if (
            megamhc is not None
            and next_mega_spec is not None
            and not state.is_spec_verify
            and not last_row_only
            and selected_rows is None
        ):
            next_nw, next_eps, next_fn, next_sc, next_bs = next_mega_spec
            megamhc_cross = megamhc.try_forward(
                routed,
                hidden,
                ffn_pre,
                ffn_post,
                ffn_comb,
                next_fn,
                next_sc,
                next_bs,
                next_nw,
                self.cfg.rms_norm_eps,
                next_eps,
                self.cfg.hc_sinkhorn_iters,
                self.cfg.hc_eps,
            )
            if megamhc_cross is not None:
                next_hidden, next_norm, next_pre, next_post, next_comb = megamhc_cross
                if next_meta_out is not None:
                    next_meta_out.append((next_pre, next_post, next_comb))
                return next_hidden, ffn_pre, next_norm
        if (
            (eff_full_window or can_shard_fused_norm)
            and next_norm_spec is not None
            and not last_row_only
            and selected_rows is None
        ):
            next_hidden, next_norm = ops.deepseek_v41_mhc_post_norm(
                routed, hidden, ffn_post, ffn_comb, ffn_pre, next_norm_spec[0], next_norm_spec[1]
            )
            if "MK_LATE_CROSS_LAYER_NORM" not in _LOGGED_OVERLAP_MARKERS:
                _LOGGED_OVERLAP_MARKERS.add("MK_LATE_CROSS_LAYER_NORM")
                logger.info(f"V41_PY_MK_LATE_CROSS_LAYER_NORM_ACTIVE rows={hidden.size(0)}")
            return next_hidden, ffn_pre, next_norm
        return self._post(routed, hidden, ffn_post, ffn_comb, eff_full_window or state.shard is not None), ffn_pre, None


class DeepseekV41Model(nn.Module):
    """The DSV4.1 decoder stack; the LM head lives in the causal-LM wrapper."""

    _replay_layer: int = -1
    _ced_tail_source_kv: bool = False

    def __init__(
        self,
        cfg: DeepseekV41Config,
        dtype: torch.dtype,
        device: torch.device,
        library_path: str,
        engram_path: str = "",
        is_pd_decode: bool = False,
    ) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.embed_tokens: nn.Module = _Dsv41ParallelEmbedding(
            cfg.vocab_size, cfg.hidden_size, cfg.tp_size, dtype=dtype, device=device
        )
        self.layers = nn.ModuleList(
            [DeepseekV41DecoderLayer(cfg, layer_id, dtype, device, library_path) for layer_id in range(cfg.n_layers)]
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.engram = (
            DeepseekV41Engram(cfg, sidecar_path=engram_path, device=device, is_pd_decode=is_pd_decode)
            if cfg.engram_layer_ids
            else None
        )
        self._pending_verify: Dsv41VerifyCacheJournal | None = None
        self._pending_tree: Dsv41TreeVerify | None = None
        self._pending_unified_commit: UnifiedGraphCommitState | None = None
        # Without bounded replay the final source serves replicated queries.
        end = max(cfg.kv_source_layer_ids, default=-1)
        self._partition_end = -1
        if (
            device.type == "musa"
            and cfg.tp_size == cfg.ep_size == 8
            and cfg.dsv41_replicated_attention
            and 0 < end < cfg.n_layers
            and (cfg.candidate_source_layer_id < 0 or cfg.candidate_source_layer_id >= end)
            and self.layers[0].moe._prefill_bf16_reduce
        ):
            self._partition_end = end
        self._replay_layer = -1
        if (
            cfg.enable_swa_bounded_replay
            and 0 <= end < cfg.n_layers - 1
            and cfg.window_size > 1
            and cfg.layers_to_capture
            and min(cfg.layers_to_capture) > end
            and max(cfg.engram_layer_ids, default=-1) <= end
        ):
            self._replay_layer = end + 1
            if self._partition_end == end and cfg.window_size <= W4A8_PADDED_MAX_ROWS:
                self._partition_end = self._replay_layer
        self._zerocopy_prefill_tail = device.type == "musa"
        self._ced_tail_source_kv = device.type == "musa" and parse_bool_env("XLLM_DSV41_CED_TAIL_SOURCE_KV", True)
        self._mk_late_l39_last1 = True
        self._mk_late_cross_layer_norm = True
        self._capture_layer_set = frozenset(cfg.layers_to_capture)
        self._engram_layer_set = frozenset(cfg.engram_layer_ids)
        self._last_layer_idx = len(self.layers) - 1
        self._has_init_mhc_hidden_pre = hasattr(torch.ops.xllm_ops, "deepseek_v41_draft_init_mhc_hidden_pre")

    def finish_target_verify(self, request_ids: Sequence[str], accepted: torch.Tensor) -> None:
        pending = self._pending_verify
        if pending is None:
            raise RuntimeError("DSV4.1 target has no pending verification")
        pending.commit(pending.accepted_lengths(request_ids, accepted))
        self._pending_verify = None

    def finish_dsv41_tree_verify(
        self, request_ids: Sequence[str], accepted: torch.Tensor, winners: torch.Tensor
    ) -> None:
        if self._pending_unified_commit is not None:
            pending = self._pending_unified_commit
            self._pending_unified_commit = None
            pending.finish(request_ids, accepted, winners)
            return
        if self._pending_tree is None:
            raise RuntimeError("DSV4.1 target has no pending tree verification")
        self._pending_tree.finish(request_ids, accepted, winners)
        self._pending_tree = None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        rope_tables: tuple[torch.Tensor, torch.Tensor],
        input_embedding: torch.Tensor | None,
        image_token_id: int,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Abandoned steps have already restored their staged writes.
        self._pending_verify = None
        self._pending_tree = None
        self._pending_unified_commit = None
        embedding = self.embed_tokens(input_ids) if input_embedding is None else input_embedding
        if not self.layers:
            return self.norm(embedding)
        state = get_execution_context(DeepseekV41AttentionStep)
        if state is None:
            raise ValueError("DSV4.1 target requires typed scheduler KV metadata")
        full_state = state
        layer_ids = input_ids
        layer_positions = (
            positions
            if (positions.ndim != 1 or (positions.dtype == torch.int64 and positions.is_contiguous()))
            else positions.to(dtype=torch.int64).contiguous()
        )
        min_part_rows = W4A8_PADDED_MAX_ROWS
        if (
            self._partition_end > 0
            and self._replay_layer == self._partition_end
            and hasattr(self.layers[0], "moe")
            and hasattr(self.layers[0].moe, "_has_ragged_backend")
            and self.layers[0].moe._has_ragged_backend(input_ids.numel(), embedding.device)
        ):
            min_part_rows = self.cfg.window_size
        if (
            self._partition_end > 0
            and not state.is_spec_verify
            and (len(state.query_lengths) == 1 or self._replay_layer == self._partition_end)
            and min_part_rows < input_ids.numel() <= W4A8_RAGGED_MAX_ROWS
        ):
            shard = Dsv41PrefillShard(input_ids.numel(), self.cfg.tp_rank, self.cfg.tp_size)
            state = replace(state, shard=shard)
            embedding = shard.select(embedding)
            layer_ids = shard.select(input_ids)
            if len(state.query_lengths) > 1 and "W7B_PACKED_PREFILL" not in _LOGGED_OVERLAP_MARKERS:
                _LOGGED_OVERLAP_MARKERS.add("W7B_PACKED_PREFILL")
                tail_total = sum(min(length, self.cfg.window_size) for length in state.query_lengths)
                logger.info(
                    f"V41_PY_W7B_PACKED_PREFILL_ACTIVE reqs={len(state.query_lengths)} "
                    f"toks={input_ids.numel()} tail={tail_total}"
                )
        if (
            state.is_spec_verify
            and embedding.device.type == "musa"
            and embedding.dtype == torch.bfloat16
            and self.cfg.hc_mult == 4
            and (embedding.size(1) % 8) == 0
            and getattr(self, "_has_init_mhc_hidden_pre", False)
        ):
            hidden, carried_pre = ops.deepseek_v41_draft_init_mhc_hidden_pre(embedding)
        else:
            hidden = embedding.unsqueeze(1).expand(-1, self.cfg.hc_mult, -1).contiguous()
            carried_pre = torch.zeros((hidden.shape[0], self.cfg.hc_mult), dtype=torch.float32, device=hidden.device)
            carried_pre[:, 0] = 1
        captured: dict[int, torch.Tensor] = {}
        prepared = get_execution_context(PreparedEngram)
        engram_step = (
            self.engram.prepare(input_ids, positions, state) if self.engram is not None and prepared is None else None
        )
        carried_norm: torch.Tensor | None = None
        carried_attn_meta: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        tail_transitioned = False
        l39_orig_rows = 0
        l39_row_idx: torch.Tensor | None = None
        capture_set = getattr(self, "_capture_layer_set", None)
        if capture_set is None:
            capture_set = frozenset(self.cfg.layers_to_capture)
        engram_set = getattr(self, "_engram_layer_set", None)
        if engram_set is None:
            engram_set = frozenset(self.cfg.engram_layer_ids)
        last_layer_idx = getattr(self, "_last_layer_idx", len(self.layers) - 1)
        mk_late_cross_layer_norm = getattr(self, "_mk_late_cross_layer_norm", False)
        mk_late_l39_last1 = getattr(self, "_mk_late_l39_last1", False)
        ced_tail_source_kv = getattr(self, "_ced_tail_source_kv", False)
        can_ced_tail_source = (
            ced_tail_source_kv
            and self._replay_layer > 0
            and not state.is_spec_verify
            and state.shard is not None
            and len(full_state.query_lengths) == 1
            and input_ids.numel() > self.cfg.window_size
            and (self._replay_layer - 1) not in capture_set
            and (self._replay_layer - 1) not in engram_set
            and state.verify is None
            and state.tree is None
        )
        if can_ced_tail_source:
            src_layer = self.layers[self._replay_layer - 1]
            can_ced_tail_source = (
                type(src_layer) is DeepseekV41DecoderLayer
                and src_layer.attention.owns_compressor
                and src_layer.attention.compress_ratio == 1
                and src_layer.attention.source_layer == self._replay_layer - 1
            )
        builtin_forward_layer = DeepseekV41DecoderLayer._forward_layer
        use_fast_prefill_ccl = (
            state.shard is not None
            and not state.is_spec_verify
            and self.cfg.tp_size == 8
            and embedding.device.type == "musa"
        )
        fast_ccl_ctx = (
            prefill_fast_collectives_context(embedding.device, self.cfg.tp_size, enabled=True)
            if use_fast_prefill_ccl
            else None
        )
        if fast_ccl_ctx is not None:
            fast_ccl_ctx.__enter__()
        try:
            for index, layer in enumerate(self.layers):
                prepublished_source_kv: tuple[torch.Tensor, int, int] | None = None
                if index == self._partition_end and index != self._replay_layer and state.shard is not None:
                    hidden = state.shard.gather(hidden)
                    carried_pre = state.shard.gather(carried_pre)
                    carried_norm = None
                    carried_attn_meta = None
                    state = full_state
                    layer_ids = input_ids
                if can_ced_tail_source and index == self._replay_layer - 1 and state.shard is not None:
                    assert type(layer) is DeepseekV41DecoderLayer
                    rope = rope_tables[int(layer.attention.compress_ratio > 0)]
                    if carried_norm is not None:
                        local_norm = carried_norm
                    elif (
                        layer._fast_prefill_post
                        and self.cfg.hidden_size == 5120
                        and 0 < hidden.size(0) <= 1024
                    ):
                        local_norm = ops.deepseek_v41_mhc_pre_norm(
                            hidden, carried_pre, layer.input_norm.weight, layer.input_norm.eps
                        )
                    else:
                        local_norm = layer.input_norm(_collapse_hc(hidden, carried_pre))
                    cache_only = getattr(state, "cache_only_prefill", False)
                    layer.attention.publish_source_kv_only(
                        local_norm, layer_positions, rope, state, read_index=not cache_only
                    )
                    shard = state.shard
                    window = self.cfg.window_size
                    n_full = input_ids.numel()
                    full_start = full_state.context_lengths[0] - n_full
                    local_pos = layer_positions.narrow(0, shard.start, shard.valid)
                    local_keys = layer.attention.compute_keys_only(
                        local_norm.narrow(0, 0, shard.valid), local_pos, rope
                    )
                    all_keys = shard.gather(local_keys)
                    if cache_only:
                        selected_full = getattr(full_state, "selected_token_idxes", None)
                        if selected_full is not None and selected_full.numel() > 0:
                            raise ValueError("DSV4.1 cache_only_prefill requires empty selected_token_idxes")
                        layer.attention.commit_swa_keys(all_keys, state, full_start)
                        if "CACHE_ONLY_EARLY_EXIT_SRC" not in _LOGGED_OVERLAP_MARKERS:
                            _LOGGED_OVERLAP_MARKERS.add("CACHE_ONLY_EARLY_EXIT_SRC")
                            logger.info(
                                f"V41_PY_CACHE_ONLY_EARLY_EXIT_SRC_ACTIVE rows={n_full} source_layer={index}"
                            )
                        empty_out = hidden.new_empty((0, self.cfg.hidden_size))
                        if capture_set:
                            empty_aux = hidden.new_empty(
                                (0, self.cfg.hidden_size * len(self.cfg.layers_to_capture))
                            )
                            return empty_out, empty_aux
                        return empty_out
                    orig_swa_floor = full_state.request_state[0].swa_floor
                    hidden = shard.gather_tail(hidden, window)
                    carried_pre = shard.gather_tail(carried_pre, window)
                    carried_norm = shard.gather_tail(local_norm, window)
                    carried_attn_meta = None
                    state = state.prefill_tail(
                        window,
                        index_topk=self.cfg.index_topk,
                        candidate_source_layer_id=self.cfg.candidate_source_layer_id,
                        candidate_topk_blocks=self.cfg.candidate_topk_blocks,
                        candidate_block_size=self.cfg.candidate_block_size,
                    )
                    layer_ids = state.select_tail(input_ids, full_state.query_lengths)
                    tail_positions = state.select_tail(positions.reshape(-1), full_state.query_lengths)
                    layer_positions = (
                        tail_positions
                        if (tail_positions.dtype == torch.int64 and tail_positions.is_contiguous())
                        else tail_positions.to(dtype=torch.int64).contiguous()
                    )
                    prepublished_source_kv = (all_keys, full_start, orig_swa_floor)
                    tail_transitioned = True
                    if "CED_TAIL_SOURCE_KV" not in _LOGGED_OVERLAP_MARKERS:
                        _LOGGED_OVERLAP_MARKERS.add("CED_TAIL_SOURCE_KV")
                        logger.info(
                            f"V41_PY_CED_TAIL_SOURCE_KV_ACTIVE layer={index} full_rows={n_full} "
                            f"tail_rows={window} full_start={full_start}"
                        )
                if index == self._replay_layer and not tail_transitioned:
                    if (
                        getattr(state, "cache_only_prefill", False)
                        and not state.is_spec_verify
                        and len(full_state.query_lengths) == 1
                    ):
                        selected_full = getattr(full_state, "selected_token_idxes", None)
                        if selected_full is not None and selected_full.numel() > 0:
                            raise ValueError("DSV4.1 cache_only_prefill requires empty selected_token_idxes")
                        if "CACHE_ONLY_EARLY_EXIT" not in _LOGGED_OVERLAP_MARKERS:
                            _LOGGED_OVERLAP_MARKERS.add("CACHE_ONLY_EARLY_EXIT")
                            logger.info(
                                f"V41_PY_CACHE_ONLY_EARLY_EXIT_ACTIVE rows={input_ids.numel()} completed_layers={index}"
                            )
                        empty_out = hidden.new_empty((0, self.cfg.hidden_size))
                        if capture_set:
                            empty_aux = hidden.new_empty(
                                (0, self.cfg.hidden_size * len(self.cfg.layers_to_capture))
                            )
                            return empty_out, empty_aux
                        return empty_out
                    carried_norm = None
                    carried_attn_meta = None
                    shard = state.shard
                    state = state.prefill_tail(
                        self.cfg.window_size,
                        index_topk=self.cfg.index_topk,
                        candidate_source_layer_id=self.cfg.candidate_source_layer_id,
                        candidate_topk_blocks=self.cfg.candidate_topk_blocks,
                        candidate_block_size=self.cfg.candidate_block_size,
                    )
                    if shard is not None or state.query_lengths != full_state.query_lengths:
                        if shard is None:
                            hidden = state.select_tail(hidden, full_state.query_lengths)
                            carried_pre = state.select_tail(carried_pre, full_state.query_lengths)
                        elif len(full_state.query_lengths) == 1 and state.query_lengths != full_state.query_lengths:
                            hidden = shard.gather_tail(hidden, self.cfg.window_size)
                            carried_pre = shard.gather_tail(carried_pre, self.cfg.window_size)
                        else:
                            slices: list[tuple[int, int]] = []
                            offset = 0
                            for ql, tl in zip(full_state.query_lengths, state.query_lengths, strict=True):
                                slices.append((offset + ql - tl, offset + ql))
                                offset += ql
                            hidden = shard.gather_slices(hidden, slices)
                            carried_pre = shard.gather_slices(carried_pre, slices)
                        layer_ids = state.select_tail(input_ids, full_state.query_lengths)
                        tail_positions = state.select_tail(positions.reshape(-1), full_state.query_lengths)
                        layer_positions = (
                            tail_positions
                            if (tail_positions.dtype == torch.int64 and tail_positions.is_contiguous())
                            else tail_positions.to(dtype=torch.int64).contiguous()
                        )
                if index in capture_set:
                    # DSpark's configured layer IDs refer to the residual entering each layer.
                    values = hidden.mean(dim=1)
                    captured[index] = values if state.shard is None else state.shard.gather(values)
                if prepared is not None and index in prepared.rows:
                    assert self.engram is not None
                    if (
                        getattr(prepared, "ready_flags", None) is not None
                        and getattr(prepared, "expected_seq", None) is not None
                    ):
                        ops.deepseek_v41_engram_wait_ready(
                            prepared.ready_flags,
                            prepared.expected_seq,
                            self.engram._layer_index[index],
                        )
                    injection = self.engram._injections[self.engram._layer_index[index]]
                    hidden = injection(hidden, prepared.rows[index], prepared.active)
                    carried_norm = None
                    carried_attn_meta = None
                elif self.engram is not None and engram_step is not None and index in engram_set:
                    inject = self.engram.inject if state.shard is None else self.engram.inject_partitioned
                    hidden = inject(index, hidden, engram_step)
                    carried_norm = None
                    carried_attn_meta = None
                next_norm_spec: tuple[torch.Tensor, float] | None = None
                next_mega_spec: tuple[torch.Tensor, float, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
                next_idx = index + 1
                next_is_transition = (
                    (state.shard is not None and next_idx == self._partition_end)
                    or (not tail_transitioned and next_idx == self._replay_layer)
                )
                next_is_ced_source = can_ced_tail_source and next_idx == self._replay_layer - 1 and state.shard is not None
                if state.shard is None and (state.is_spec_verify or mk_late_cross_layer_norm):
                    if index < last_layer_idx:
                        if next_idx not in engram_set and not next_is_transition:
                            next_layer = self.layers[next_idx]
                            next_norm_spec = (next_layer.input_norm.weight, next_layer.input_norm.eps)
                            if (
                                not state.is_spec_verify
                                and type(next_layer) is DeepseekV41DecoderLayer
                            ):
                                next_mega_spec = (
                                    next_layer.input_norm.weight,
                                    next_layer.input_norm.eps,
                                    next_layer.hc_attn_fn,
                                    next_layer.hc_attn_scale,
                                    next_layer.hc_attn_base,
                                )
                    else:
                        next_norm_spec = (self.norm.weight, self.norm.eps)
                elif state.shard is not None and not state.is_spec_verify and index < last_layer_idx:
                    if next_idx not in engram_set and not next_is_transition:
                        next_layer = self.layers[next_idx]
                        if type(next_layer) is DeepseekV41DecoderLayer:
                            next_norm_spec = (next_layer.input_norm.weight, next_layer.input_norm.eps)
                            if not next_is_ced_source:
                                next_mega_spec = (
                                    next_layer.input_norm.weight,
                                    next_layer.input_norm.eps,
                                    next_layer.hc_attn_fn,
                                    next_layer.hc_attn_scale,
                                    next_layer.hc_attn_base,
                                )
                rope = rope_tables[int(layer.attention.compress_ratio > 0)]
                l39_last1 = False
                l39_multi = False
                if (
                    index == last_layer_idx
                    and mk_late_l39_last1
                    and not state.is_spec_verify
                    and state.shard is None
                    and len(state.query_lengths) >= 1
                    and all(ql > 0 for ql in state.query_lengths)
                    and sum(state.query_lengths) == hidden.size(0)
                    and hidden.size(0) > len(state.query_lengths)
                ):
                    l39_selected_ok = True
                    selected_idxes = getattr(state, "selected_token_idxes", None)
                    if selected_idxes is not None:
                        if selected_idxes.device.type != "cpu" or selected_idxes.ndim != 1:
                            l39_selected_ok = False
                        else:
                            expected_ends: list[int] = []
                            cursor = 0
                            for ql in state.query_lengths:
                                cursor += ql
                                expected_ends.append(cursor - 1)
                            l39_selected_ok = selected_idxes.tolist() == expected_ends
                    if l39_selected_ok:
                        l39_last1 = len(state.query_lengths) == 1
                        l39_multi = not l39_last1
                forward_layer = getattr(layer, "_forward_layer", None)
                uses_builtin_layer_event = (
                    type(layer) is DeepseekV41DecoderLayer
                    and getattr(forward_layer, "__func__", None) is builtin_forward_layer
                )
                next_meta_holder: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
                forward_layer_kwargs: dict[str, object] = {}
                if uses_builtin_layer_event:
                    forward_layer_kwargs["record_after_attn"] = True
                    if carried_attn_meta is not None:
                        forward_layer_kwargs["precomputed_attn_meta"] = carried_attn_meta
                    if next_mega_spec is not None:
                        forward_layer_kwargs["next_mega_spec"] = next_mega_spec
                        forward_layer_kwargs["next_meta_out"] = next_meta_holder
                    if prepublished_source_kv is not None:
                        forward_layer_kwargs["prepublished_source_kv"] = prepublished_source_kv
                if l39_last1:
                    l39_orig_rows = hidden.size(0)
                    hidden, carried_pre, carried_norm = layer._forward_layer(
                        hidden,
                        carried_pre,
                        layer_ids,
                        layer_positions,
                        rope,
                        state,
                        image_token_id,
                        precomputed_input_norm=carried_norm,
                        next_norm_spec=next_norm_spec,
                        last_row_only=True,
                        **forward_layer_kwargs,
                    )
                elif l39_multi:
                    l39_orig_rows = hidden.size(0)
                    end_indices: list[int] = []
                    cursor = 0
                    for ql in state.query_lengths:
                        cursor += ql
                        end_indices.append(cursor - 1)
                    l39_row_idx = torch.tensor(end_indices, dtype=torch.int64, device=hidden.device)
                    hidden, carried_pre, carried_norm = layer._forward_layer(
                        hidden,
                        carried_pre,
                        layer_ids,
                        layer_positions,
                        rope,
                        state,
                        image_token_id,
                        precomputed_input_norm=carried_norm,
                        next_norm_spec=next_norm_spec,
                        selected_rows=l39_row_idx,
                        **forward_layer_kwargs,
                    )
                else:
                    hidden, carried_pre, carried_norm = layer._forward_layer(
                        hidden,
                        carried_pre,
                        layer_ids,
                        layer_positions,
                        rope,
                        state,
                        image_token_id,
                        precomputed_input_norm=carried_norm,
                        next_norm_spec=next_norm_spec,
                        **forward_layer_kwargs,
                    )
                carried_attn_meta = next_meta_holder[0] if next_meta_holder else None
                if not uses_builtin_layer_event:
                    record_layer_event(index)
        finally:
            if fast_ccl_ctx is not None:
                fast_ccl_ctx.__exit__(None, None, None)
            async_state = getattr(engram_step, "async_state", None)
            if async_state is not None:
                async_state.cancel()
        output = carried_norm if carried_norm is not None else self.norm(_collapse_hc(hidden, carried_pre))
        if l39_row_idx is not None and l39_orig_rows > output.size(0):
            full_output = output.new_zeros((l39_orig_rows, output.size(1)))
            full_output.index_copy_(0, l39_row_idx, output)
            output = full_output
        elif l39_orig_rows > 1 and output.size(0) == 1:
            full_output = output.new_zeros((l39_orig_rows, output.size(1)))
            full_output[-1:].copy_(output)
            output = full_output
        self._pending_verify = state.verify
        self._pending_tree = state.tree
        if not captured:
            return output
        auxiliary = torch.cat([captured[index] for index in self.cfg.layers_to_capture], dim=-1)
        if state.query_lengths != full_state.query_lengths:
            if self._zerocopy_prefill_tail and getattr(full_state, "selected_token_idxes", None) is None:
                if "ZEROCOPY_PREFILL_TAIL" not in _LOGGED_OVERLAP_MARKERS:
                    _LOGGED_OVERLAP_MARKERS.add("ZEROCOPY_PREFILL_TAIL")
                    logger.info(
                        f"V41_PY_ZEROCOPY_PREFILL_TAIL_ACTIVE tail_rows={output.size(0)} "
                        f"full_rows={sum(full_state.query_lengths)}"
                    )
                return output, auxiliary
            return state.pad_tail(output, full_state.query_lengths), state.pad_tail(auxiliary, full_state.query_lengths)
        return output, auxiliary


class DeepseekV41ForCausalLM(PyModelBase):
    """DSV4.1 entry point driven by the C++ PyCausalLM bridge."""

    cache_multimodal_embeddings = True
    _decode_fp8_lm_head: bool = False
    _decode_fp8_lm_head_min_m: int = 61

    def __init__(
        self,
        config: Mapping[str, object],
        *,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None,
        library_path: str = "",
    ) -> None:
        super().__init__()
        merged = merge_text_config(config)
        self.device = torch.device(str(merged.get("device", "musa")))
        self.dtype = self.resolve_dtype(merged.get("dtype") or merged.get("torch_dtype"))
        if self.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise NotImplementedError("MUSA DSV4.1 requires BF16 activations or FP8 weights")
        self.cfg = DeepseekV41Config.from_dict(merged)
        from xllm.python_v2.platforms.musa.models.deepseek_v41_sample_verify import (
            EAGER_SEED_MIX,
            DeepseekV41SampleVerifyRunner,
        )

        self._fast_topk_rng_seq = EAGER_SEED_MIX
        self._fast_topk_logged = 0
        self._last_graph_local_logits: tuple[int, torch.Tensor] | None = None
        self._reuse_graph_logits = True
        self._reuse_graph_logits_logged = 0
        self._sample_verify_runner = DeepseekV41SampleVerifyRunner()
        library_path = library_path or str(merged.get("dsv41_target_sparse_attention_path", ""))
        engram_path = str(merged.get("dsv41_engram_hash_state_path", ""))
        self.enable_disagg_pd = bool(merged.get("enable_disagg_pd", False))
        self.instance_role = str(merged.get("instance_role", "DEFAULT")).upper()
        is_pd_prefill = self.enable_disagg_pd and self.instance_role == "PREFILL"
        is_pd_decode = self.enable_disagg_pd and self.instance_role == "DECODE"
        self.model = DeepseekV41Model(self.cfg, self.dtype, self.device, library_path, engram_path, is_pd_decode)
        self.q6_graphs = Dsv41Q6Graphs(supported_device=self.device.type == "musa" and not is_pd_prefill)
        self.vision_model: DeepseekV41Vision | None = None
        if bool(merged.get("is_multimodal", False)):
            vision_cfg = DeepseekV41VisionConfig.from_dict(config)
            if not vision_cfg.enabled or vision_cfg.out_hidden_size != self.cfg.hidden_size:
                raise ValueError("DSV4.1 vision geometry must match the language model")
            self.vision_model = DeepseekV41Vision(vision_cfg, torch.bfloat16, self.device, tp_size=self.cfg.tp_size)
        self.lm_head = ColumnParallelLinear(
            self.cfg.hidden_size,
            self.cfg.vocab_size // self.cfg.tp_size,
            self.cfg.tp_size,
            gather_output=True,
            dtype=self.dtype,
            device=self.device,
        )
        self.register_buffer("_lm_head_fp8_t", None, persistent=False)
        self.register_buffer("_lm_head_col_scale", None, persistent=False)
        self._decode_fp8_lm_head = (
            parse_bool_env("XLLM_DSV41_DECODE_FP8_DENSE", True)
            and parse_bool_env("XLLM_DSV41_DECODE_FP8_LM_HEAD", True)
            and self.device.type == "musa"
        )
        self._decode_fp8_lm_head_min_m = parse_positive_int_env(
            "XLLM_DSV41_DECODE_FP8_MIN_M", default_sqmma_max_m(self.device) + 1
        )
        self._decode_fp8_lm_head_logged = False
        self._rope_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self.image_token_id = int(merged.get("image_token_id", -1))
        if state_dicts is not None:
            self.load_weights(state_dicts)

    def reset_graphs(self) -> None:
        self.q6_graphs.reset()
        if hasattr(self, "_sample_verify_runner"):
            self._sample_verify_runner.reset()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> object:
        if positions.ndim == 2 and positions.size(0) == 3:
            positions = positions[0].contiguous()
        state = try_get_execution_context(DeepseekV41AttentionStep)
        is_graph_output = False
        raw_output: object | None = None
        if self.q6_graphs.enabled and state is not None:
            raw_output = try_live_graph(self, input_ids, positions, input_embedding, state)
            if raw_output is not None:
                is_graph_output = True
        if raw_output is None:
            self._last_graph_local_logits = None
            raw_output = self.model(input_ids, positions, self._rope_tables(), input_embedding, self.image_token_id)
        if state is not None and state.is_spec_verify and hasattr(self, "_sample_verify_runner"):
            verified = self._sample_verify_runner.try_verify(
                self, raw_output, positions, state, is_graph_output=is_graph_output
            )
            if verified is not None:
                return verified
            if state.tree is not None:
                raise RuntimeError("dsv41_tree_verify declined by Python sample_verify")
        return raw_output

    def supports_tree_verify(self) -> bool:
        return True

    @torch.inference_mode()
    def finish_target_verify(self, request_ids: Sequence[str], accepted: torch.Tensor) -> None:
        self.model.finish_target_verify(request_ids, accepted)

    @torch.inference_mode()
    def finish_dsv41_tree_verify(
        self, request_ids: Sequence[str], accepted: torch.Tensor, winners: torch.Tensor
    ) -> None:
        self.model.finish_dsv41_tree_verify(request_ids, accepted, winners)

    def project_local_lm_head(self, hidden: torch.Tensor, *, allow_fp8: bool = True) -> torch.Tensor:
        rows = hidden.size(0)
        if (
            allow_fp8
            and self._decode_fp8_lm_head
            and self._lm_head_fp8_t is not None
            and self._lm_head_col_scale is not None
            and rows > 0
            and rows >= self._decode_fp8_lm_head_min_m
            and hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
        ):
            xf, xs = ops.deepseek_v41_mk_bf16_to_rowwise_fp8_pad16(hidden)
            if not self._decode_fp8_lm_head_logged:
                self._decode_fp8_lm_head_logged = True
                logger.info(f"V41_PY_DECODE_FP8_LM_HEAD_ACTIVE rows={rows}")
            return torch._scaled_mm(
                xf,
                self._lm_head_fp8_t,
                scale_a=xs,
                scale_b=self._lm_head_col_scale,
                out_dtype=torch.bfloat16,
            )[:rows]
        weight = self.lm_head.weight
        pad16_max_m = 16
        if rows <= pad16_max_m and (rows % 16) != 0:
            padded_rows = (rows + 15) & ~15
            in_pad = torch.zeros((padded_rows, hidden.size(1)), dtype=hidden.dtype, device=hidden.device)
            in_pad[:rows].copy_(hidden)
            return torch.nn.functional.linear(in_pad, weight)[:rows]
        return torch.nn.functional.linear(hidden, weight)

    @torch.no_grad()
    def compute_logits(
        self,
        hidden: torch.Tensor,
        selected_idxes: torch.Tensor | None,
        *,
        allow_fp8: bool = False,
    ) -> torch.Tensor:
        if selected_idxes is not None and selected_idxes.numel() > 0:
            if hidden.size(0) == 0:
                raise ValueError("DSV4.1 compute_logits received non-empty selected_idxes with 0 hidden rows")
            if selected_idxes.device.type == "cpu":
                min_idx = int(selected_idxes.min().item())
                max_idx = int(selected_idxes.max().item())
                if min_idx < 0 or max_idx >= hidden.size(0):
                    raise ValueError(
                        f"DSV4.1 compute_logits selected_idxes [{min_idx}, {max_idx}] "
                        f"out of bounds for {hidden.size(0)} hidden rows"
                    )
            hidden = hidden.index_select(0, selected_idxes)
        local = self.project_local_lm_head(hidden, allow_fp8=allow_fp8)
        if self.cfg.tp_size <= 1:
            return local
        return distributed.tp_all_gather(local, dim=-1, world_size=self.cfg.tp_size)

    @torch.inference_mode()
    def project_greedy_tokens_from_local(self, local: torch.Tensor) -> torch.Tensor | None:
        """Reduce greedy argmax from precomputed local sharded LM head logits."""
        rows = local.size(0)
        if rows == 0:
            return torch.empty((0,), dtype=torch.int64, device=local.device)
        if self.cfg.tp_size <= 1:
            return local.argmax(dim=-1).to(torch.int64)
        if local.device.type != "musa" or local.dtype != torch.bfloat16:
            return None
        try:
            import xllm_runtime
        except ImportError:
            return None
        vocab_offset = self.cfg.tp_rank * local.size(1)
        packed = ops.deepseek_v41_local_argmax_pack_bf16(local.contiguous(), vocab_offset)
        tokens_2d = torch.empty((rows, 1), dtype=torch.int64, device=local.device)
        empty_prev = tokens_2d.view(-1)[:0]
        ag_argmax = getattr(xllm_runtime, "dsv41_allgather_argmax", None)
        if rows <= 1024 and ag_argmax is not None and ag_argmax(packed, empty_prev, tokens_2d, 0):
            return tokens_2d.view(rows)
        ag_fn = getattr(xllm_runtime, "dsv41_allgather", None)
        if ag_fn is None:
            return None
        gathered = ag_fn(packed)
        if gathered is None:
            return None
        dummy_prev = torch.empty((rows,), dtype=torch.int64, device=local.device)
        ops.deepseek_v41_dspark_reduce_tp_argmax_packed(
            gathered.view(self.cfg.tp_size, rows, 4), dummy_prev, tokens_2d, 0
        )
        return tokens_2d.view(rows)

    @torch.inference_mode()
    def project_greedy_tokens(self, hidden: torch.Tensor) -> torch.Tensor | None:
        """Project local sharded LM head and reduce greedy argmax without full-vocab gather."""
        if hidden.ndim != 2:
            return None
        rows = hidden.size(0)
        if rows == 0:
            return torch.empty((0,), dtype=torch.int64, device=hidden.device)
        local = self.project_local_lm_head(hidden)
        return self.project_greedy_tokens_from_local(local)

    @torch.no_grad()
    def project_fast_topk_sample(
        self,
        hidden: torch.Tensor,
        max_top_k: int,
        unique_token_ids: torch.Tensor | None,
        unique_token_counts: torch.Tensor | None,
        unique_token_ids_lens: torch.Tensor | None,
        frequency_penalties: torch.Tensor | None,
        presence_penalties: torch.Tensor | None,
        repetition_penalties: torch.Tensor | None,
        temperatures: torch.Tensor | None,
        top_k: torch.Tensor | None,
        top_p: torch.Tensor | None,
        do_sample: torch.Tensor | None,
        *,
        query_lengths: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """TP-sharded fused penalty + top-K + top-P sampling without full-vocab gather."""
        if (
            hidden.ndim != 2
            or max_top_k < 1
            or max_top_k > 256
            or hidden.device.type != "musa"
            or hidden.dtype != torch.bfloat16
            or self.lm_head.weight.dtype != torch.bfloat16
        ):
            return None
        world = self.cfg.tp_size
        k_pad = min(256, (max_top_k + 1) & ~1)
        if world * k_pad > 2048:
            return None
        rows = hidden.size(0)
        if rows == 0:
            return (
                torch.empty((0,), dtype=torch.int64, device=hidden.device),
                torch.empty((0, k_pad), dtype=torch.int32, device=hidden.device),
                torch.empty((0, k_pad), dtype=torch.float32, device=hidden.device),
            )
        if (unique_token_ids is None) != (unique_token_counts is None) or (
            unique_token_ids is None
        ) != (unique_token_ids_lens is None):
            return None
        if unique_token_ids is not None and unique_token_counts is not None and unique_token_ids_lens is not None:
            if (
                unique_token_ids.ndim != 2
                or unique_token_counts.shape != unique_token_ids.shape
                or unique_token_ids_lens.ndim != 1
                or unique_token_ids_lens.size(0) != unique_token_ids.size(0)
                or unique_token_ids.device != hidden.device
                or unique_token_counts.device != hidden.device
                or unique_token_ids_lens.device != hidden.device
                or not unique_token_ids.is_contiguous()
                or not unique_token_counts.is_contiguous()
                or not unique_token_ids_lens.is_contiguous()
                or unique_token_ids.dtype != torch.int64
                or unique_token_counts.dtype != torch.int32
                or unique_token_ids_lens.dtype != torch.int32
            ):
                return None

        qlen_tensor: torch.Tensor | None = None
        if query_lengths is not None:
            qlen_list = [int(q) for q in query_lengths]
            if not qlen_list or any(q <= 0 for q in qlen_list) or sum(qlen_list) != rows:
                return None
            qlen_tensor = torch.tensor(qlen_list, dtype=torch.int64, device=hidden.device)

        def _expand_rows(tensor: torch.Tensor | None, *, expect_1d: bool) -> tuple[bool, torch.Tensor | None]:
            if tensor is None:
                return True, None
            if expect_1d and tensor.ndim != 1:
                return False, None
            if not expect_1d and tensor.ndim == 0:
                return False, None
            if tensor.device != hidden.device or not tensor.is_contiguous():
                return False, None
            src_rows = tensor.size(0)
            if src_rows == rows:
                return True, tensor
            if qlen_tensor is not None:
                if src_rows != qlen_tensor.numel():
                    return False, None
                return True, tensor.repeat_interleave(qlen_tensor, dim=0)
            # C++ py_causal_lm.cpp:956 passes 12 positional args without query_lengths;
            # keep uniform divisibility expansion for fixed-width DSpark verify batches.
            if src_rows > 0 and rows % src_rows == 0:
                return True, tensor.repeat_interleave(rows // src_rows, dim=0)
            return False, None

        expanded: list[torch.Tensor | None] = []
        for tensor, expect_1d in (
            (unique_token_ids, False),
            (unique_token_counts, False),
            (unique_token_ids_lens, True),
            (frequency_penalties, True),
            (presence_penalties, True),
            (repetition_penalties, True),
            (temperatures, True),
            (top_k, True),
            (top_p, True),
            (do_sample, True),
        ):
            ok, tensor_exp = _expand_rows(tensor, expect_1d=expect_1d)
            if not ok:
                return None
            expanded.append(tensor_exp)
        (
            unique_token_ids,
            unique_token_counts,
            unique_token_ids_lens,
            frequency_penalties,
            presence_penalties,
            repetition_penalties,
            temperatures,
            top_k,
            top_p,
            do_sample,
        ) = expanded
        cached_local = self._last_graph_local_logits
        if (
            self._reuse_graph_logits
            and cached_local is not None
            and hidden.data_ptr() == cached_local[0]
            and rows == cached_local[1].size(0)
        ):
            local = cached_local[1]
            if self.cfg.tp_rank == 0 and self._reuse_graph_logits_logged < 4:
                self._reuse_graph_logits_logged += 1
                logger.info(f"V41_PY_MK_REUSE_GRAPH_LOGITS_ACTIVE rows={rows}")
        else:
            local = self.project_local_lm_head(hidden).contiguous()
        vocab_offset = (self.cfg.tp_rank * local.size(1)) if world > 1 else 0
        packed = ops.deepseek_v41_local_penalty_topk_bf16(
            local,
            vocab_offset,
            k_pad,
            unique_token_ids,
            unique_token_counts,
            unique_token_ids_lens,
            frequency_penalties,
            presence_penalties,
            repetition_penalties,
            temperatures,
        )
        if world == 1:
            gathered = packed.view(1, rows, k_pad, 2)
        else:
            packed_2d = packed.view(rows, k_pad * 2).contiguous()
            gathered_raw: torch.Tensor | None = None
            try:
                import xllm_runtime

                ag_fn = getattr(xllm_runtime, "dsv41_allgather", None)
                if ag_fn is not None:
                    gathered_raw = ag_fn(packed_2d)
            except ImportError:
                gathered_raw = None
            if gathered_raw is None:
                gathered_raw = distributed.tp_all_gather(packed_2d, dim=0, world_size=world)
            gathered = gathered_raw.view(world, rows, k_pad, 2)
        self._fast_topk_rng_seq = (self._fast_topk_rng_seq + 1) & 0x7FFFFFFFFFFFFFFF
        if self._fast_topk_rng_seq == 0:
            self._fast_topk_rng_seq = 1
        next_tokens, sparse_ids, sparse_probs = ops.deepseek_v41_merge_topk_topp_sample(
            gathered,
            top_k,
            top_p,
            do_sample,
            None,
            self._fast_topk_rng_seq,
        )
        if self.cfg.tp_rank == 0 and self._fast_topk_logged < 4:
            self._fast_topk_logged += 1
            logger.info(
                f"V41_PY_FAST_TOPK_SAMPLING_ACTIVE rows={rows} max_k={max_top_k} k_pad={k_pad} world={world}"
            )
        return next_tokens, sparse_ids, sparse_probs

    def encode_multimodal(self, data: MultimodalData, token_counts: EncoderTokenCounts) -> EncoderOutputs:
        if token_counts.get("video"):
            raise ValueError("DSV4.1 only supports image inputs")
        counts = token_counts.get("image", [])
        if not counts:
            return {}
        if self.vision_model is None:
            raise RuntimeError("DSV4.1 images require the Python vision model")
        pixels, grid = data["pixel_values"], data["image_grid_thw"]
        valid_pixels = isinstance(pixels, torch.Tensor) or (
            isinstance(pixels, (list, tuple)) and all(isinstance(p, torch.Tensor) for p in pixels)
        )
        if not valid_pixels or not isinstance(grid, torch.Tensor):
            raise TypeError("DSV4.1 vision pixels and grids must be tensors")
        embeddings = self.vision_model(pixels, grid)
        if [embedding.shape[0] for embedding in embeddings] != counts:
            raise ValueError("DSV4.1 image feature rows do not match the processor token counts")
        return {"image|embedding": embeddings}

    def prepare_multimodal_inputs(self, input_ids: torch.Tensor, data: MultimodalData) -> MultimodalInputs:
        embeddings = self.model.embed_tokens(input_ids)
        if ("image|embedding" in data) != ("image|mask" in data):
            raise ValueError("DSV4.1 image embeddings and masks must be paired")
        return MultimodalInputs(inputs_embeds=merge_multimodal_embeddings(embeddings, data))

    def _rope_tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._rope_cache is None:
            self._rope_cache = build_deepseek_v41_attention_rope(self.cfg, self.device)
        return self._rope_cache

    def warmup_jit_kernels(self) -> None:
        """Compile the DSV4.1 Triton kernels before the pipeline captures graphs."""
        from xllm.python_v2.platforms.musa.ops.triton import deepseek_v41 as jit_ops

        jit_ops.indexer_score_warmup()

    def graph_query_width(self) -> int:
        return 0

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        del inputs
        return False

    # Checkpoint name -> module attribute for the dense (non-expert) tensors.
    _DENSE_MAP = {
        "norm.weight": "model.norm",
    }

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        """Load target weights, including its vocabulary and optional vision tower."""
        rank = self.cfg.tp_rank if tp_rank is None else tp_rank
        size = self.cfg.tp_size if tp_size is None else tp_size
        if (rank, size) != (self.cfg.tp_rank, self.cfg.tp_size):
            raise ValueError("DSV4.1 weight-loader TP does not match model TP")
        loaded = 0
        missing: list[str] = []
        for head_key in ("lm_head.weight", "model.lm_head.weight", "model.head.weight", "head.weight"):
            head = lookup_state_tensor(state_dicts, head_key)
            if head is not None:
                rows = self.lm_head.weight.shape[0]
                self.lm_head.weight.copy_(head.narrow(0, rank * rows, rows))
                if (
                    self._decode_fp8_lm_head
                    and self.lm_head.weight.dtype == torch.bfloat16
                    and self.lm_head.weight.size(0) % 16 == 0
                    and self.lm_head.weight.size(1) % 16 == 0
                    and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
                ):
                    wf = self.lm_head.weight.float()
                    sc = (wf.abs().amax(dim=1, keepdim=True) / 448.0).clamp_min(1.0e-12)
                    q = (wf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                    self._lm_head_fp8_t = q.t()
                    self._lm_head_col_scale = sc.t().contiguous()
                    logger.info(
                        f"V41_PY_DECODE_FP8_LM_HEAD_READY min_m={self._decode_fp8_lm_head_min_m}"
                    )
                loaded += 1
                break
        else:
            missing.append("head.weight")
        embed = lookup_state_tensor(state_dicts, "embed.weight")
        if embed is None:
            missing.append("embed.weight")
        else:
            embed_weight = self.model.embed_tokens.weight
            cols = embed_weight.shape[1]
            src = embed.narrow(1, rank * cols, cols) if cols != embed.shape[1] else embed
            embed_weight.data.copy_(src.to(embed_weight.dtype))
            loaded += 1
        if self.vision_model is not None:
            self.vision_model.load_weights(state_dicts)
        if self.model.engram is not None:
            self.model.engram.load_weights(state_dicts)
        for name, target in self._DENSE_MAP.items():
            tensor = lookup_state_tensor(state_dicts, name)
            if tensor is None:
                missing.append(name)
                continue
            module = self._resolve(target)
            module.weight.data.copy_(tensor.to(module.weight.dtype))
            loaded += 1
        for layer_id, layer in enumerate(self.model.layers):
            loaded += self._load_attention(state_dicts, layer_id, layer, missing)
            if self.device.type == "musa" and (layer_id + 1) % 8 == 0 and hasattr(torch.musa, "empty_cache"):
                torch.musa.empty_cache()
        if missing:
            raise NotImplementedError(
                f"DSV4.1 loaded {loaded} dense tensors but is missing {len(missing)}; first missing: {missing[:4]}"
            )

        if self.device.type == "musa":
            is_native_fp4 = any(getattr(layer.moe, "_is_native_fp4", False) for layer in self.model.layers)
            if is_native_fp4:
                from xllm.python_v2.platforms.musa.ops.mate.deepseek_v41 import warmup_fp4_kernels

                first_moe = self.model.layers[0].moe
                warmup_fp4_kernels(
                    self.device,
                    down_input_scale=first_moe._fp4_down_input_scale,
                    gu_so_path=first_moe._fp4_gu_so,
                    dn_so_path=first_moe._fp4_dn_so,
                )
            else:
                from xllm.python_v2.platforms.musa.ops.mate.deepseek_v41 import warmup_w4a8_masked_gemm

                # The target and draft share this MATE specialization on each worker.
                warmup_w4a8_masked_gemm()

        # VLM startup also needs both scorers when graph warmup is disabled.
        if self.device.type == "musa" and self.cfg.index_source_layer_ids:
            from xllm.python_v2.platforms.musa.ops.triton.deepseek_v41 import indexer_score_warmup

            indexer_score_warmup()
        gc.collect()
        if self.device.type == "musa" and hasattr(torch.musa, "empty_cache"):
            torch.musa.empty_cache()

    def _resolve(self, path: str) -> nn.Module:
        node: nn.Module = self
        for part in path.split("."):
            node = getattr(node, part)
        return node

    def _load_attention(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        layer_id: int,
        layer: DeepseekV41DecoderLayer,
        missing: list[str],
    ) -> int:
        loaded, attention_missing = layer.attention.load_weights(state_dicts)
        missing.extend(attention_missing)
        for name, module in (
            ("attn_norm", layer.input_norm),
            ("ffn_norm", layer.ffn_norm),
        ):
            weight = lookup_state_tensor(state_dicts, f"layers.{layer_id}.{name}.weight")
            if weight is None:
                missing.append(f"layers.{layer_id}.{name}")
                continue
            module.weight.data.copy_(weight.to(module.weight.dtype))
            loaded += 1
        for part in ("attn", "ffn"):
            for term in ("fn", "scale", "base"):
                name = f"layers.{layer_id}.hc_{part}_{term}"
                tensor = lookup_state_tensor(state_dicts, name)
                if tensor is None:
                    missing.append(name)
                    continue
                getattr(layer, f"hc_{part}_{term}").data.copy_(tensor.to(torch.float32))
                loaded += 1
            bind_bf16 = layer._bf16_prefill or (layer._mhc_bf16_prefill_opt and layer._tail_meta)
            if bind_bf16 or layer._wmma_max_rows > 0:
                fn = getattr(layer, f"hc_{part}_fn").detach().bfloat16()
                if layer._wmma_max_rows > 0:
                    # The verify kernel reads a full 32-row tile. Only 24 rows are learned.
                    wmma = torch.nn.functional.pad(fn, (0, 0, 0, 8)).contiguous()
                    setattr(layer, f"hc_{part}_wmma", wmma)
                    if bind_bf16:
                        setattr(layer, f"hc_{part}_bf16", wmma[: fn.size(0)])
                elif bind_bf16:
                    setattr(layer, f"hc_{part}_bf16", fn)
        moe_loaded, moe_missing = layer.moe.load_weights(state_dicts)
        loaded += moe_loaded
        missing.extend(moe_missing)
        return loaded
