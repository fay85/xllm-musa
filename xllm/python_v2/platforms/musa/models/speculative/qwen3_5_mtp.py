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

"""Qwen3.5 MTP draft resources; C++ owns proposal scheduling and verification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from scripts.logger import logger
from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.model_executor.model_output import ModelOutput as V2ModelOutput
from xllm.python_v2.platforms.musa.execution_metadatas.pcp_metadata import PcpMetadata
from xllm.python_v2.platforms.musa.models.base import PyModelBase, lookup_state_tensor
from xllm.python_v2.platforms.musa.models.qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5ForCausalLM,
    Qwen3_5Model,
    _resolve_language_model_root,
)
from xllm.python_v2.platforms.musa.ops.fp8_lm_head import MusaFP8DraftLMHead, supports_fp8_draft_lm_head
from xllm.python_v2.platforms.musa.ops.linear import (
    ColumnParallelLinear,
    bf16_linear_avoid_m1_gemv,
    prepare_column_parallel_weight,
)
from xllm.python_v2.platforms.musa.ops.normalization import GemmaRMSNorm
from xllm.python_v2.utils.utils import merge_text_config

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict


class _MtpStateDict:
    def __init__(self, states: Sequence[Mapping[str, torch.Tensor] | StateDict]) -> None:
        self._states = states
        self._mtp_root = next(
            (root for root in ("mtp.", "model.mtp.") if lookup_state_tensor(states, root + "fc.weight") is not None),
            None,
        )
        self._embedding = next(
            (
                lookup_state_tensor(states, root + "embed_tokens.weight")
                for root in ("model.language_model.", "language_model.model.", "model.", "")
                if lookup_state_tensor(states, root + "embed_tokens.weight") is not None
            ),
            None,
        )
        if self._mtp_root is None or self._embedding is None:
            raise KeyError("MTP checkpoint requires mtp.fc.weight and shared token embeddings")

    def has(self, name: str) -> bool:
        return self.get_tensor(name) is not None

    def get_tensor(self, name: str) -> torch.Tensor | None:
        if name == "embed_tokens.weight":
            return self._embedding
        return lookup_state_tensor(self._states, self._mtp_root + name)


class Qwen3_5MtpModel(Qwen3_5Model):
    def __init__(self, cfg: Qwen3_5Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__(cfg, dtype, device)
        self.pre_fc_norm_embedding = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.pre_fc_norm_hidden = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.fc = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False, dtype=dtype, device=device)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | V2ModelOutput:
        pcp_meta = get_execution_context(PcpMetadata) if self.cfg.cp_size > 1 else None
        if pcp_meta is not None:
            local_ids = pcp_meta.shard_rows(input_ids, dim=0)
            embedding = self.embed_tokens(local_ids)
            if pcp_meta.sharded_input_embedding is not None:
                if input_embedding is not None:
                    raise ValueError("Qwen3.5 MTP received both full and sharded input embeddings")
                carried_hidden = pcp_meta.sharded_input_embedding.tensor
            elif input_embedding is None:
                carried_hidden = embedding
            else:
                carried_hidden = pcp_meta.shard_rows(input_embedding, dim=0)
            if carried_hidden.shape != embedding.shape:
                raise ValueError("Qwen3.5 MTP carried hidden must match token embeddings")
            hidden = self.fc(
                torch.cat(
                    (self.pre_fc_norm_embedding(embedding), self.pre_fc_norm_hidden(carried_hidden)),
                    dim=-1,
                )
            )
            return super().forward(input_ids, positions, hidden, pre_sharded_input=True)
        fc_input = None
        if (
            input_embedding is not None
            and self.cfg.tp_size == 2
            and self.layers
            and input_ids.device.type == "musa"
            and input_ids.ndim == 1
        ):
            tp_norm0 = self.layers[0]._tp_norm
            if tp_norm0 is not None and hasattr(tp_norm0, "ipc_embed_all_gather_dual_gemma_rmsnorm_concat"):
                fc_input = tp_norm0.ipc_embed_all_gather_dual_gemma_rmsnorm_concat(
                    input_ids,
                    self.embed_tokens.weight,
                    input_embedding,
                    self.pre_fc_norm_embedding.weight,
                    self.pre_fc_norm_hidden.weight,
                    self.pre_fc_norm_embedding.eps,
                )
        if fc_input is None:
            embedding = self.embed_tokens(input_ids)
            carried_hidden = embedding if input_embedding is None else input_embedding
            if carried_hidden.shape != embedding.shape:
                raise ValueError("Qwen3.5 MTP carried hidden must match token embeddings")
            fc_input = torch.cat(
                (self.pre_fc_norm_embedding(embedding), self.pre_fc_norm_hidden(carried_hidden)), dim=-1
            )
        hidden = bf16_linear_avoid_m1_gemv(fc_input, self.fc.weight) if self.fc.bias is None else None
        if hidden is None:
            hidden = self.fc(fc_input)
        return super().forward(input_ids, positions, hidden)

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
    ) -> None:
        state = _MtpStateDict(state_dicts)
        super().load_weights([state])
        for name, parameter in (
            ("fc.weight", self.fc.weight),
            ("pre_fc_norm_embedding.weight", self.pre_fc_norm_embedding.weight),
            ("pre_fc_norm_hidden.weight", self.pre_fc_norm_hidden.weight),
        ):
            value = state.get_tensor(name)
            if value is None:
                raise KeyError(f"MTP checkpoint tensor not found: {name}")
            if value.shape != parameter.shape:
                raise ValueError(f"MTP checkpoint tensor {name} has invalid shape")
            parameter.copy_(value)


class Qwen3_5MtpForCausalLM(Qwen3_5ForCausalLM):
    model_class = Qwen3_5MtpModel

    @staticmethod
    def _weights_equal_chunked(a: torch.Tensor, b: torch.Tensor, *, chunk_rows: int = 8192) -> bool:
        if a is b:
            return True
        if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
            return False
        rows = a.shape[0]
        for r0 in range(0, rows, chunk_rows):
            r1 = min(rows, r0 + chunk_rows)
            if not torch.equal(a.narrow(0, r0, r1 - r0), b.narrow(0, r0, r1 - r0)):
                return False
        return True

    @staticmethod
    def _same_device(a: torch.device, b: torch.device) -> bool:
        if a.type != b.type:
            return False
        if a.index == b.index:
            return True
        if a.type == "musa" and (a.index is None or b.index is None):
            current = int(torch.musa.current_device())
            return (current if a.index is None else a.index) == (current if b.index is None else b.index)
        return False

    @staticmethod
    def _lm_head_version_token(head: object, weight: torch.Tensor) -> tuple[int, int | None, int]:
        tensor_version = None if torch.is_inference(weight) else int(weight._version)
        return (
            int(getattr(head, "_weight_version", 0)),
            tensor_version,
            int(weight.data_ptr()),
        )

    def _maybe_build_fp8_draft_lm_head(self, weight: torch.Tensor) -> MusaFP8DraftLMHead | None:
        if self._same_device(weight.device, self.device) and supports_fp8_draft_lm_head(weight):
            return MusaFP8DraftLMHead.from_bf16_weight(weight, tp_size=self.cfg.tp_size)
        return None

    def share_lm_head(self, source: PyModelBase) -> None:
        source_head = source.get_lm_head()
        if source_head is None:
            return
        source_cfg = getattr(source, "cfg", None)
        if source_cfg is None or getattr(source_cfg, "tp_size", None) != self.cfg.tp_size:
            return
        expected_shape = (self.cfg.vocab_size // self.cfg.tp_size, self.cfg.hidden_size)
        source_weight = getattr(source_head, "weight", None)
        source_tp = getattr(source_head, "tp_size", None)
        if (
            source_weight is None
            or not self._same_device(source_weight.device, self.device)
            or source_weight.dtype != self.dtype
            or tuple(source_weight.shape) != expected_shape
            or (source_tp is not None and source_tp != self.cfg.tp_size)
        ):
            return
        source_version = self._lm_head_version_token(source_head, source_weight)
        if self.lm_head is None:
            self._fp8_draft_lm_head = None
            self.lm_head = source_head
            self._lm_head_is_aliased = True
            self._aliased_lm_head_version = source_version
            self._fp8_draft_lm_head = self._maybe_build_fp8_draft_lm_head(source_weight)
            return
        if bool(getattr(self, "_lm_head_is_aliased", False)):
            if (
                self.lm_head is source_head
                and getattr(self, "_fp8_draft_lm_head", None) is not None
                and getattr(self, "_aliased_lm_head_version", None) == source_version
            ):
                return
            self._fp8_draft_lm_head = None
            self.lm_head = source_head
            self._lm_head_is_aliased = True
            self._aliased_lm_head_version = source_version
            self._fp8_draft_lm_head = self._maybe_build_fp8_draft_lm_head(source_weight)
            return
        own_weight = getattr(self.lm_head, "weight", None)
        if own_weight is not None and self._weights_equal_chunked(own_weight, source_weight):
            self.lm_head = source_head
            self._lm_head_is_aliased = True
            self._aliased_lm_head_version = source_version
            if getattr(self, "_fp8_draft_lm_head", None) is None:
                self._fp8_draft_lm_head = self._maybe_build_fp8_draft_lm_head(source_weight)

    def draft_greedy_tokens(self, hidden: torch.Tensor) -> torch.Tensor | None:
        draft_head = getattr(self, "_fp8_draft_lm_head", None)
        if draft_head is not None:
            return draft_head.greedy_tokens(hidden)
        return None

    def tp_greedy_tokens(self, hidden: torch.Tensor) -> torch.Tensor:
        tokens = self.draft_greedy_tokens(hidden)
        if tokens is not None:
            return tokens
        return super().tp_greedy_tokens(hidden)

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
    ) -> None:
        self.model.load_weights(state_dicts)
        rank, world = self.cfg.tp_rank, self.cfg.tp_size
        mtp_state = _MtpStateDict(state_dicts)
        draft_head = mtp_state.get_tensor("lm_head.weight")
        if draft_head is not None:
            head = draft_head
        else:
            root = _resolve_language_model_root(state_dicts) or ""
            head = lookup_state_tensor(state_dicts, "lm_head.weight")
            if head is None and self.cfg.tie_word_embeddings:
                head = lookup_state_tensor(state_dicts, root + "embed_tokens.weight")
            if head is None:
                raise KeyError("Qwen3.5 checkpoint output-head weight 'lm_head.weight' not found")
        if tuple(head.shape) != (self.cfg.vocab_size, self.cfg.hidden_size):
            raise ValueError("Qwen3.5 LM-head weight shape mismatch")
        rows = self.cfg.vocab_size // world
        if self.lm_head is None or bool(getattr(self, "_lm_head_is_aliased", False)):
            self.lm_head = ColumnParallelLinear(
                self.cfg.hidden_size,
                rows,
                world,
                gather_output=True,
                dtype=self.dtype,
                device=self.device,
                avoid_m1_gemv=True,
            )
        self._lm_head_is_aliased = False
        self._aliased_lm_head_version = None
        self._fp8_draft_lm_head = None
        self.lm_head.weight.copy_(head.narrow(0, rank * rows, rows))
        self._fp8_draft_lm_head = self._maybe_build_fp8_draft_lm_head(self.lm_head.weight.data)
        if self._fp8_draft_lm_head is not None:
            logger.info(
                "[MUSA_DRAFT_FP8_LM_HEAD] rank=%d local_rows=%d hidden=%d",
                rank,
                self.lm_head.weight.shape[0],
                self.lm_head.weight.shape[1],
            )
        self.lm_head.weight.data = prepare_column_parallel_weight(self.lm_head.weight.data)
        self.lm_head._weight_version = int(getattr(self.lm_head, "_weight_version", 0)) + 1

    def precompile_draft_kernels(self) -> None:
        if self.cfg.weight_quant_method == "fp8" or self._fp8_draft_lm_head is not None:
            self._precompile_fp8_gemm()
            from mate.gemm import _get_bmm_module

            with torch.musa.device(self.device):
                _get_bmm_module()
        head = self.lm_head
        if head is None or head.tp_size == 1:
            return
        from xllm.python_v2.platforms.musa.ops.tilelang.distributed_argmax import (
            pack_candidates_kernel,
            select_candidate_kernel,
        )

        pack_candidates_kernel(str(head.weight.dtype).removeprefix("torch."), head.weight.shape[0])
        select_candidate_kernel(head.tp_size, head.weight.shape[0])

    def __init__(
        self,
        config: Mapping[str, object],
        *,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None,
    ) -> None:
        config = merge_text_config(config)
        layers = max(int(config.get("num_nextn_predict_layers", config.get("mtp_num_hidden_layers", 1))), 1)
        config.update(
            n_layers=layers, num_hidden_layers=layers, layer_types=("full_attention",) * layers, layers_to_capture=()
        )
        self._shared_vocab_lm_head = False
        self._fp8_draft_lm_head: MusaFP8DraftLMHead | None = None
        super().__init__(config, state_dicts=state_dicts)


__all__ = ["Qwen3_5MtpForCausalLM", "Qwen3_5MtpModel"]
