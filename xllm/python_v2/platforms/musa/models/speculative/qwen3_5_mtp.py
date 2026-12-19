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
from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadata
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.models.base import PyModelBase, lookup_state_tensor
from xllm.python_v2.platforms.musa.models.qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5ForCausalLM,
    Qwen3_5Model,
    _resolve_language_model_root,
)
from xllm.python_v2.platforms.musa.ops.distributed.pcp_context import (
    build_pcp_context,
    drain_pending_deferred_sync,
    get_pcp_sharded_input_embedding,
)
from xllm.python_v2.platforms.musa.ops.fp8_lm_head import (
    MusaCompactFP8DraftLMHead,
    get_musa_mtp_lm_head_config,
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
    ) -> torch.Tensor:
        if self.cfg.cp_size > 1:
            (
                skip_pcp_gather,
                pcp_input_is_sharded,
                _defer_sync,
                is_final_prefill_chunk,
                selected_token_idxes,
            ) = self._get_musa_pcp_step_config()
            pcp_ctx = build_pcp_context(
                num_rows=positions.shape[-1],
                cp_size=self.cfg.cp_size,
                cp_rank=self.cfg.cp_rank,
                instance_role=self.cfg.instance_role,
                enable_prefix_cache=self.cfg.enable_prefix_cache,
                max_tokens_per_chunk_for_prefill=self.cfg.max_tokens_per_chunk_for_prefill,
                paged_metadata=get_execution_context(PagedAttentionMetadata),
                gdn_metadata=get_execution_context(GdnMetadata),
                is_final_prefill_chunk=is_final_prefill_chunk,
            )
            if pcp_ctx is not None:
                local_ids = pcp_ctx.shard_rows(input_ids, dim=0)
                embedding = self.embed_tokens(local_ids)
                if input_embedding is None and pcp_input_is_sharded:
                    input_embedding = get_pcp_sharded_input_embedding()
                if input_embedding is None:
                    carried_hidden = embedding
                elif pcp_input_is_sharded:
                    carried_hidden = input_embedding
                else:
                    carried_hidden = pcp_ctx.shard_rows(input_embedding, dim=0)
                if carried_hidden.shape != embedding.shape:
                    raise ValueError("Qwen3.5 MTP carried hidden must match token embeddings")
                hidden = self.fc(
                    torch.cat(
                        (self.pre_fc_norm_embedding(embedding), self.pre_fc_norm_hidden(carried_hidden)),
                        dim=-1,
                    )
                )
                out = super().forward(
                    input_ids,
                    positions,
                    hidden,
                    pcp_ctx=pcp_ctx,
                    skip_pcp_gather=skip_pcp_gather,
                    defer_pcp_state_sync=False,
                    selected_token_idxes=selected_token_idxes,
                    pre_sharded_input=True,
                )
                drain_pending_deferred_sync()
                return out
        embedding = self.embed_tokens(input_ids)
        carried_hidden = embedding if input_embedding is None else input_embedding
        if carried_hidden.shape != embedding.shape:
            raise ValueError("Qwen3.5 MTP carried hidden must match token embeddings")
        hidden = self.fc(
            torch.cat((self.pre_fc_norm_embedding(embedding), self.pre_fc_norm_hidden(carried_hidden)), dim=-1)
        )
        out = super().forward(input_ids, positions, hidden)
        if self.cfg.cp_size > 1:
            drain_pending_deferred_sync()
        return out

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        state = _MtpStateDict(state_dicts)
        super().load_weights([state], tp_rank, tp_size)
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

    def share_lm_head(self, source: PyModelBase) -> None:
        super().share_lm_head(source)
        if self._fp8_target_lm_head is None:
            self._fp8_target_lm_head = getattr(source, "_fp8_target_lm_head", None)

    def try_compact_greedy_tokens(self, hidden: torch.Tensor) -> torch.Tensor | None:
        if self._compact_draft_lm_head is None:
            return None
        return self._compact_draft_lm_head.greedy_tokens(hidden)

    def precompile_draft_kernels(self) -> None:
        if self._compact_draft_lm_head is not None and self.cfg.tp_size == 2:
            if self._compact_draft_lm_head.use_fp8:
                from mate.jit.gemm_ops import get_gemm_ops_module

                from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import precompile_quantize_kernel

                get_gemm_ops_module()
                precompile_quantize_kernel(self.cfg.hidden_size, vector_width=4)
            return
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
        self._compact_draft_lm_head: MusaCompactFP8DraftLMHead | None = None
        super().__init__(config, state_dicts=state_dicts)

    def _load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        tp_rank: int | None,
        tp_size: int | None,
    ) -> None:
        enable_draft_fp8, draft_vocab_path, _ = get_musa_mtp_lm_head_config()
        if (enable_draft_fp8 or draft_vocab_path) and self.device.type == "musa":
            self.model.load_weights(state_dicts, tp_rank, tp_size)
            rank = self.cfg.tp_rank if tp_rank is None else tp_rank
            world = self.cfg.tp_size if tp_size is None else tp_size
            root = _resolve_language_model_root(state_dicts) or ""
            head = lookup_state_tensor(state_dicts, "lm_head.weight")
            if head is None and self.cfg.tie_word_embeddings:
                head = lookup_state_tensor(state_dicts, root + "embed_tokens.weight")
            if head is None:
                raise KeyError("Qwen3.5 checkpoint output-head weight 'lm_head.weight' not found")
            if tuple(head.shape) != (self.cfg.vocab_size, self.cfg.hidden_size):
                raise ValueError("Qwen3.5 LM-head weight shape mismatch")
            self._compact_draft_lm_head = MusaCompactFP8DraftLMHead.from_full_weight(
                head,
                tp_rank=rank,
                tp_size=world,
                device=self.device,
                vocab_path=draft_vocab_path,
                use_fp8=enable_draft_fp8,
            )
            # Release draft's redundant BF16 LMHead weight; share_lm_head will borrow target's.
            self.lm_head = None
            logger.info(
                "[MUSA_MTP_COMPACT_DRAFT_LM_HEAD] rank=%d tp=%d fp8=%s compact_vocab=%d",
                rank,
                world,
                self._compact_draft_lm_head.use_fp8,
                self._compact_draft_lm_head.global_ids.numel()
                if self._compact_draft_lm_head.global_ids is not None
                else self.cfg.vocab_size,
            )
            return
        super()._load_weights(state_dicts, tp_rank, tp_size)


__all__ = ["Qwen3_5MtpForCausalLM", "Qwen3_5MtpModel"]
