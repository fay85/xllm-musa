from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.platforms.musa.attention_metadata_view import VerifyStateView
from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadata
from xllm.python_v2.platforms.musa.execution_metadatas.ple_metadata import PleCache, PleMetadata

from .linear import ColumnParallelLinear
from .normalization import GemmaRMSNorm, grouped_norm


class PLE(nn.Module):
    def __init__(self, cfg, layer_id, dtype, device):
        super().__init__()
        self.cfg, self.layer_id = cfg, layer_id
        width = cfg.hc_count * cfg.hidden_size
        self.key_value_proj = ColumnParallelLinear(
            cfg.ple_embed_dim, width + cfg.hidden_size, 1, dtype=dtype, device=device
        )
        self.norm_key, self.norm_query, self.norm_conv = (
            GemmaRMSNorm(width, cfg.rms_norm_eps, dtype, device) for _ in range(3)
        )
        self.conv1d = nn.Conv1d(
            width, width, cfg.ple_conv_kernel_size, groups=width, bias=False, dtype=dtype, device=device
        )

    def load_table(self, get):
        cfg = self.cfg
        self.multipliers = get("layer_multipliers").cpu().long().flatten().clone()
        self.sizes = get("ngram_heads_vocab_sizes").cpu().long().flatten().clone()
        self.offsets = get("ngram_heads_offsets").cpu().long().flatten().clone()
        self.scale = get("ngram_embedding.weight_scale").cpu().float().item() if cfg.fp8 else 1.0
        for index in range(cfg.split_ngram_parts):
            shard = get(f"ngram_embedding.shard_{index}.weight")
            if index == 0:
                self.table = torch.empty(
                    (len(shard) * cfg.split_ngram_parts, shard.size(1)), dtype=shard.dtype, device="cpu"
                )
            target = self.table.chunk(cfg.split_ngram_parts)[index]
            if shard.shape != target.shape or shard.dtype != target.dtype:
                raise ValueError("Inconsistent PLE shards")
            target.copy_(shard)
        self._fp8_lut = None
        if self.table.element_size() == 1:
            values = torch.arange(256, dtype=torch.uint8).view(self.table.dtype)
            self._fp8_lut = (values.float() * self.scale).bfloat16()

    def _window_indices(self, windows: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        windows = windows.flip(-1)
        mixed = windows[:, 0] * self.multipliers[0]
        blocks = []
        reset = torch.zeros_like(mixed, dtype=torch.bool)
        for shift in range(1, cfg.ngram_size):
            previous = windows[:, shift].masked_fill(reset, cfg.eos_token_id)
            reset |= previous == cfg.eos_token_id
            mixed = mixed ^ (previous * self.multipliers[shift])
            blocks.append(mixed)
        hashes = torch.stack(blocks, 1).repeat_interleave(cfg.heads_per_ngram, 1)
        return (hashes % self.sizes + self.offsets).flatten()

    def _gather_embedding(self, sequences: torch.Tensor, staging: torch.Tensor) -> None:
        cfg = self.cfg
        if (
            self.key_value_proj.weight.device.type == "musa"
            and staging.dtype == torch.bfloat16
            and (self._fp8_lut is not None or (self.table.dtype == torch.bfloat16 and self.scale == 1.0))
        ):
            torch.ops.xllm_ops.qwen4_ple_gather_cpu_embedding(
                sequences,
                self.multipliers,
                self.sizes,
                self.offsets,
                self.table,
                self._fp8_lut,
                staging,
                cfg.eos_token_id,
                cfg.ngram_size,
                cfg.heads_per_ngram,
            )
            return
        windows = sequences.unfold(1, cfg.ngram_size, 1).reshape(-1, cfg.ngram_size)
        rows = self.table.index_select(0, self._window_indices(windows))
        staging.copy_(rows.view_as(staging).float().mul_(self.scale))

    def _mix(
        self, streams: torch.Tensor, embedding: torch.Tensor, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key, value = self.key_value_proj(embedding).split(
            (self.cfg.hc_count * self.cfg.hidden_size, self.cfg.hidden_size), dim=-1
        )
        if streams.device.type == "musa" and streams.dtype == torch.bfloat16 and self.cfg.hidden_size % 8 == 0:
            gated, normalized = torch.ops.xllm_ops.qwen4_ple_gate_and_conv_norm(
                key,
                value,
                streams,
                self.norm_key.weight,
                self.norm_query.weight,
                self.norm_conv.weight,
                self.norm_key.eps,
            )
            output = torch.ops.xllm_ops.qwen4_ple_short_conv_silu_add(
                normalized, gated, streams, history, self.conv1d.weight[:, 0], self.cfg.ngram_size
            )
            if history.ndim == 3:
                normalized = normalized.reshape(history.size(0), -1, normalized.size(-1))
                if normalized.size(1) > 1:
                    return output, torch.cat((history, normalized), dim=1)
            length = history.size(-2)
            if normalized.size(-2) >= length:
                return output, normalized.narrow(-2, normalized.size(-2) - length, length)
            return output, torch.cat((history[..., normalized.size(-2) :, :], normalized), dim=-2)
        key = grouped_norm(key.view_as(streams), self.norm_key)
        query = grouped_norm(streams, self.norm_query)
        dot = (key.float() * query.float()).sum(-1).to(streams.dtype)
        score = (dot.float() / self.cfg.hidden_size**0.5).to(streams.dtype).float()
        gate = torch.sigmoid(score.sign() * score.abs().clamp_min(1e-6).sqrt()).to(streams.dtype)
        gated = gate.unsqueeze(-1) * value.unsqueeze(1)
        normalized = grouped_norm(gated, self.norm_conv).flatten(1)
        if history.ndim == 3:
            normalized = normalized.reshape(history.size(0), -1, normalized.size(-1))
        joined = torch.cat((history, normalized), dim=-2)
        conv = sum(
            joined.narrow(-2, tap * self.cfg.ngram_size, normalized.size(-2)).float() * weight.float()
            for tap, weight in enumerate(self.conv1d.weight[:, 0].unbind(-1))
        )
        output = streams + (gated + F.silu(conv.to(streams.dtype)).view_as(streams))
        if history.ndim == 3 and normalized.size(1) > 1:
            return output, joined
        return output, joined[..., -history.size(-2) :, :]

    @staticmethod
    def _read_slots(meta: GdnMetadata) -> torch.Tensor:
        return torch.where(meta.has_initial_state & (meta.read_state_indices > 0), meta.read_state_indices, 0).long()

    @staticmethod
    def _windows(cache: torch.Tensor, reads: torch.Tensor, tokens: torch.Tensor, width: int) -> torch.Tensor:
        contexts = cache.index_select(0, reads)
        return torch.cat((contexts, tokens.long().reshape(-1, width)), dim=1)

    def prepare_graph_embedding(self, meta: GdnMetadata, state: PleCache, tokens: torch.Tensor) -> None:
        """Use one host staging buffer and one stable device address per graph entry.

        Reading windows to the host is blocking on the same graph stream, so
        it also completes the previous replay's transfer before host reuse.
        """
        verify = meta.verify_state
        if verify is None:
            windows = self._windows(state.tokens[:, 0], self._read_slots(meta), tokens, 1)
        else:
            reads = verify.checkpoint_read_indices.clamp_min(0).long()
            windows = self._windows(state.tokens.flatten(0, 1), reads, tokens, verify.query_width)
        embedding, staging = state.embedding, state.staging
        assert embedding is not None and staging is not None
        self._gather_embedding(windows.cpu(), staging)
        embedding.copy_(staging, non_blocking=staging.is_pinned())

    def forward(self, streams: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        meta = get_execution_context(GdnMetadata)
        state = get_execution_context(PleMetadata).caches[self.layer_id]
        cfg = self.cfg
        verify = meta.verify_state
        if verify is not None:
            return self._verify(streams, tokens, verify, state)
        reads = self._read_slots(meta)
        histories = state.convolution[:, 0].index_select(0, reads)
        if state.embedding is not None:
            output, updated = self._mix(streams, state.embedding, histories)
            windows = self._windows(state.tokens[:, 0], reads, tokens, 1)
            slots = meta.write_state_indices.long().clamp_min(0)
            for cache, data in ((state.tokens[:, 0], windows[:, 1:]), (state.convolution[:, 0], updated)):
                active = (slots > 0).view(-1, *([1] * (data.ndim - 1)))
                cache.index_copy_(0, slots, torch.where(active, data, cache[0]))
            return output
        bounds = meta.cu_seqlens.tolist()
        contexts = state.tokens[:, 0].index_select(0, reads).cpu()
        tokens = tokens.cpu().long().flatten()
        results = []
        for request, slot in enumerate(meta.write_state_indices.tolist()):
            begin, end = bounds[request : request + 2]
            current = streams[begin:end]
            sequence = torch.cat((contexts[request], tokens[begin:end]))
            weight = self.key_value_proj.weight
            staging = torch.empty((end - begin, cfg.ple_embed_dim), dtype=weight.dtype, device="cpu")
            self._gather_embedding(sequence.unsqueeze(0), staging)
            embedding = staging.to(weight.device)
            output, updated = self._mix(current, embedding, histories[request])
            results.append(output)
            if slot > 0:
                state.tokens[slot, 0].copy_(sequence[-(cfg.ngram_size - 1) :])
                state.convolution[slot, 0].copy_(updated)
        return torch.cat(results)

    def _verify(
        self, streams: torch.Tensor, tokens: torch.Tensor, meta: VerifyStateView, state: PleCache
    ) -> torch.Tensor:
        reads = meta.checkpoint_read_indices.clamp_min(0).long()
        embedding = state.embedding
        if embedding is None:
            staging = torch.empty((tokens.numel(), self.cfg.ple_embed_dim), dtype=streams.dtype)
            windows = self._windows(state.tokens.flatten(0, 1), reads, tokens, meta.query_width)
            self._gather_embedding(windows.cpu(), staging)
            embedding = staging.to(streams.device)
        histories = state.convolution.flatten(0, 1).index_select(0, reads)
        output, joined = self._mix(streams, embedding, histories)
        if streams.device.type == "musa" and reads.numel() * state.tokens.size(2) <= 512:
            torch.ops.xllm_ops.qwen4_ple_update_verify_checkpoints(
                state.tokens, state.convolution, meta.checkpoint_read_indices, meta.write_state_indices, tokens, joined
            )
        else:
            sequences = self._windows(state.tokens.flatten(0, 1), reads, tokens, meta.query_width)
            windows = sequences.unfold(1, state.tokens.size(2), 1)[:, 1:]
            conv = joined.unfold(1, state.convolution.size(2), 1)[:, 1:].transpose(-1, -2)
            slots = meta.write_state_indices.long().clamp_min(0)
            for cache, data in ((state.tokens, windows), (state.convolution, conv)):
                active = (slots > 0).view(-1, *([1] * (data.ndim - 1)))
                cache.index_copy_(0, slots, torch.where(active, data, cache[0]))
        return output
