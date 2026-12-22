from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from xllm.python_v2.model_executor.forward_context import get_execution_context

from ..execution_metadatas.gdn_metadata import GdnMetadata
from ..execution_metadatas.ple_metadata import PleCache, PleMetadata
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

    def _embed_windows(self, windows: torch.Tensor) -> torch.Tensor:
        indices = self._window_indices(windows)
        rows = self.table.index_select(0, indices).reshape(len(windows), self.cfg.ple_embed_dim)
        return (rows.float() * self.scale).to(self.key_value_proj.weight)

    def _mix(
        self, streams: torch.Tensor, embedding: torch.Tensor, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key, value = self.key_value_proj(embedding).split(
            (self.cfg.hc_count * self.cfg.hidden_size, self.cfg.hidden_size), dim=-1
        )
        key = grouped_norm(key.view_as(streams), self.norm_key)
        query = grouped_norm(streams, self.norm_query)
        dot = (key.float() * query.float()).sum(-1).to(streams.dtype)
        score = (dot.float() / self.cfg.hidden_size**0.5).to(streams.dtype).float()
        gate = torch.sigmoid(score.sign() * score.abs().clamp_min(1e-6).sqrt()).to(streams.dtype)
        gated = gate.unsqueeze(-1) * value.unsqueeze(1)
        normalized = grouped_norm(gated, self.norm_conv).flatten(1)
        if history.ndim == 3:
            normalized = normalized.unsqueeze(1)
        joined = torch.cat((history, normalized), dim=-2)
        conv = sum(
            joined.narrow(-2, tap * self.cfg.ngram_size, normalized.size(-2)).float() * weight.float()
            for tap, weight in enumerate(self.conv1d.weight[:, 0].unbind(-1))
        )
        output = streams + (gated + F.silu(conv.to(streams.dtype)).view_as(streams))
        return output, joined[..., -history.size(-2) :, :]

    @staticmethod
    def _read_slots(meta: GdnMetadata) -> torch.Tensor:
        return torch.where(meta.has_initial_state & (meta.read_state_indices > 0), meta.read_state_indices, 0).long()

    def _decode_windows(self, meta: GdnMetadata, state: PleCache, tokens: torch.Tensor) -> torch.Tensor:
        contexts = state.tokens.index_select(0, self._read_slots(meta))
        return torch.cat((contexts, tokens.long().reshape(-1, 1)), dim=1)

    def prepare_graph_embedding(self, meta: GdnMetadata, state: PleCache, tokens: torch.Tensor) -> None:
        """Use one host staging buffer and one stable device address per graph entry.

        Reading windows to the host is blocking on the same graph stream, so
        it also completes the previous replay's transfer before host reuse.
        """
        windows = self._decode_windows(meta, state, tokens).cpu()
        indices = self._window_indices(windows)
        embedding, staging = state.embedding, state.staging
        assert embedding is not None and staging is not None
        rows = staging.view(-1, self.table.size(1))
        if staging.dtype == self.table.dtype and self.scale == 1.0:
            torch.index_select(self.table, 0, indices, out=rows)
        else:
            rows.copy_(self.table.index_select(0, indices).float().mul_(self.scale))
        embedding.copy_(staging, non_blocking=staging.is_pinned())

    def forward(self, streams: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        meta = get_execution_context(GdnMetadata)
        state = get_execution_context(PleMetadata).caches[self.layer_id]
        cfg = self.cfg
        reads = self._read_slots(meta)
        histories = state.convolution.index_select(0, reads)
        if state.embedding is not None:
            output, updated = self._mix(streams, state.embedding, histories)
            windows = self._decode_windows(meta, state, tokens)
            slots = meta.write_state_indices.long().clamp_min(0)
            for cache, data in ((state.tokens, windows[:, 1:]), (state.convolution, updated)):
                active = (slots > 0).view(-1, *([1] * (data.ndim - 1)))
                cache.index_copy_(0, slots, torch.where(active, data, cache[0]))
            return output
        bounds = meta.cu_seqlens.tolist()
        contexts = state.tokens.index_select(0, reads).cpu()
        tokens = tokens.cpu().long().flatten()
        results = []
        for request, slot in enumerate(meta.write_state_indices.tolist()):
            begin, end = bounds[request : request + 2]
            current = streams[begin:end]
            sequence = torch.cat((contexts[request], tokens[begin:end]))
            embedding = self._embed_windows(sequence.unfold(0, cfg.ngram_size, 1))
            output, updated = self._mix(current, embedding, histories[request])
            results.append(output)
            if slot > 0:
                state.tokens[slot].copy_(sequence[-(cfg.ngram_size - 1) :])
                state.convolution[slot].copy_(updated)
        return torch.cat(results)
