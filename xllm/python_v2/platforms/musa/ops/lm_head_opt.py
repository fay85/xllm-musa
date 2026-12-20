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

"""Optional block-FP8 and compact-vocabulary LM head acceleration for MUSA."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn

from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.ops.linear import ColumnParallelLinear, prepare_column_parallel_weight
from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import fp8_linear


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def quantize_weight_block_fp8(weight_bf16: torch.Tensor, block_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a contiguous [N, K] BF16 matrix into 128x128 block-scaled E4M3 FP8."""
    if weight_bf16.ndim != 2 or weight_bf16.dtype != torch.bfloat16:
        raise ValueError("Block-FP8 LM head quantization requires a 2D BF16 matrix")
    rows, cols = weight_bf16.shape
    if rows % block_size or cols % block_size:
        raise ValueError(f"Block-FP8 LM head dimensions ({rows}, {cols}) must divide by {block_size}")
    w_f32 = weight_bf16.contiguous().to(torch.float32)
    blocks = w_f32.view(rows // block_size, block_size, cols // block_size, block_size)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-10)
    scales = (amax / 448.0).contiguous()
    quantized = (blocks / scales[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(rows, cols)
    return quantized.contiguous(), scales.to(torch.float32).contiguous()


def load_draft_vocab_ids(path: str, vocab_size: int) -> torch.Tensor:
    """Load unique compact draft token IDs (one integer per line)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    ids: list[int] = []
    seen: set[int] = set()
    for line in lines:
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        token_id = int(text.split()[0])
        if not 0 <= token_id < vocab_size:
            raise ValueError(f"Draft vocab token ID {token_id} out of range [0, {vocab_size})")
        if token_id not in seen:
            seen.add(token_id)
            ids.append(token_id)
    if not ids:
        raise ValueError(f"Draft vocab file {path!r} contains no valid token IDs")
    return torch.tensor(ids, dtype=torch.int64)


class MusaBlockFP8LMHead(nn.Module):
    """Block-FP8 target LM head with optional exact BF16 top-K logit rescoring."""

    def __init__(
        self,
        weight_bf16: torch.Tensor,
        *,
        tp_size: int,
        gather_output: bool,
        rescore_top_k: int = 16,
    ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.gather_output = gather_output
        self.rescore_top_k = max(0, int(rescore_top_k))
        weight_c = weight_bf16.detach().contiguous()
        fp8_w, fp8_s = quantize_weight_block_fp8(weight_c)
        self.weight = nn.Parameter(weight_c, requires_grad=False)
        self.register_buffer("fp8_weight", fp8_w)
        self.register_buffer("fp8_scale", fp8_s)
        self.register_parameter("bias", None)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = fp8_linear(hidden, self.fp8_weight, self.fp8_scale)
        if (
            self.rescore_top_k > 0
            and hidden.device.type == "musa"
            and hasattr(torch.ops.xllm_ops, "rescore_top_logits")
        ):
            torch.ops.xllm_ops.rescore_top_logits(hidden.contiguous(), self.weight, logits, self.rescore_top_k)
        if self.gather_output and self.tp_size > 1:
            logits = distributed.tp_all_gather(logits, dim=-1, world_size=self.tp_size)
        return logits


class MusaCompactDraftLMHead(nn.Module):
    """Compact (e.g., 65536-token) greedy draft LM head in BF16 or block-FP8."""

    def __init__(
        self,
        local_weight_bf16: torch.Tensor,
        *,
        tp_size: int,
        vocab_ids: torch.Tensor | None,
        use_fp8: bool,
        rescore_top_k: int = 0,
    ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.use_fp8 = use_fp8
        self.rescore_top_k = max(0, int(rescore_top_k))
        self.local_vocab_size = int(local_weight_bf16.shape[0])
        weight_c = local_weight_bf16.detach().contiguous()
        if use_fp8:
            fp8_w, fp8_s = quantize_weight_block_fp8(weight_c)
            self.register_buffer("fp8_weight", fp8_w)
            self.register_buffer("fp8_scale", fp8_s)
            if self.rescore_top_k > 0:
                self.weight = nn.Parameter(weight_c, requires_grad=False)
            else:
                self.register_parameter("weight", None)
        else:
            self.weight = nn.Parameter(prepare_column_parallel_weight(weight_c), requires_grad=False)
            self.register_buffer("fp8_weight", None)
            self.register_buffer("fp8_scale", None)
        if vocab_ids is not None:
            self.register_buffer("vocab_ids", vocab_ids.to(device=local_weight_bf16.device, dtype=torch.int64))
        else:
            self.register_buffer("vocab_ids", None)

    def greedy(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.use_fp8:
            logits = fp8_linear(hidden, self.fp8_weight, self.fp8_scale)
            if (
                self.rescore_top_k > 0
                and self.weight is not None
                and hidden.device.type == "musa"
                and hasattr(torch.ops.xllm_ops, "rescore_top_logits")
            ):
                torch.ops.xllm_ops.rescore_top_logits(hidden.contiguous(), self.weight, logits, self.rescore_top_k)
        else:
            logits = torch.nn.functional.linear(hidden, self.weight)
        local_or_compact = distributed.tp_argmax(logits, self.tp_size)
        if self.vocab_ids is not None:
            return self.vocab_ids.index_select(0, local_or_compact)
        return local_or_compact


def maybe_build_target_fp8_lm_head(lm_head: ColumnParallelLinear) -> nn.Module:
    """Wrap target LM head with block-FP8 + exact BF16 rescore when opted in."""
    if not env_flag("XLLM_PYV2_TARGET_FP8_LM_HEAD", False):
        return lm_head
    weight = lm_head.weight.data
    if weight.device.type != "musa" or weight.dtype != torch.bfloat16:
        return lm_head
    if weight.shape[0] % 128 or weight.shape[1] % 128:
        return lm_head
    rescore_k = int(os.environ.get("XLLM_PYV2_LM_HEAD_RESCORE_TOPK", "16"))
    return MusaBlockFP8LMHead(
        weight,
        tp_size=lm_head.tp_size,
        gather_output=lm_head.gather_output,
        rescore_top_k=rescore_k,
    )


def maybe_build_draft_lm_head(
    full_head_weight: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    tp_rank: int,
    tp_size: int,
) -> MusaCompactDraftLMHead | None:
    """Build an optional compact and/or FP8 greedy draft LM head for MTP."""
    vocab_path = os.environ.get("XLLM_PYV2_DRAFT_VOCAB_PATH", "").strip()
    use_fp8 = env_flag("XLLM_PYV2_DRAFT_FP8_LM_HEAD", False)
    if not vocab_path and not use_fp8:
        return None
    vocab_size = int(full_head_weight.shape[0])
    vocab_ids: torch.Tensor | None = None
    if vocab_path:
        vocab_ids = load_draft_vocab_ids(vocab_path, vocab_size)
        if vocab_ids.numel() % tp_size:
            raise ValueError(f"Draft vocab size {vocab_ids.numel()} must divide tp_size={tp_size}")
        rows = vocab_ids.numel() // tp_size
        local_ids = vocab_ids.narrow(0, tp_rank * rows, rows)
        local_weight = full_head_weight.index_select(0, local_ids.to(full_head_weight.device)).to(
            device=device, dtype=dtype
        )
    else:
        rows = vocab_size // tp_size
        local_weight = full_head_weight.narrow(0, tp_rank * rows, rows).to(device=device, dtype=dtype)
    if use_fp8 and (local_weight.shape[0] % 128 or local_weight.shape[1] % 128 or device.type != "musa"):
        use_fp8 = False
    rescore_k = int(os.environ.get("XLLM_PYV2_DRAFT_LM_HEAD_RESCORE_TOPK", "0"))
    return MusaCompactDraftLMHead(
        local_weight,
        tp_size=tp_size,
        vocab_ids=vocab_ids,
        use_fp8=use_fp8,
        rescore_top_k=rescore_k,
    )
