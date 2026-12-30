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

"""Compressed indexer scoring, selection, and tree-attention helpers for DeepSeek-V4.1."""

from __future__ import annotations

import torch

from scripts.logger import logger
from xllm.python_v2.platforms.musa.deepseek_v41_verify_replay import (
    StagedCompressedLayer,
    StagedSwaLayer,
    VerifyGraphCapacity,
)
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
    DeepseekV41AttentionStep,
    Dsv41LayerCache,
    Dsv41RequestAttentionState,
)
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_tree import Dsv41PackedTreeRows
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_verify import (
    Dsv41CacheRows,
    Dsv41SwaScatter,
    compressed_cache_rows,
    pair_pool_rows,
    swa_cache_rows,
)
from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops
from xllm.python_v2.platforms.musa.ops.distributed import communication

_MATE_QUERY_TILE = 512
_SCORE_TILE_BYTES = 32 * 1024 * 1024
_IPC_TOPK_AG_MAX_BYTES = 262144
_LOGGED_ATTN_MARKERS: set[str] = set()


def _clear_prefill_cache(local: object, *, clear_rows: bool = True, clear_picks: bool = True) -> None:
    if clear_rows and hasattr(local, "packed_rows"):
        local.packed_rows = None
        local.packed_base_rows = 0
        local.packed_source_layer = -1
    if clear_picks and hasattr(local, "packed_picks"):
        local.packed_picks = None
        local.packed_topk = None
        local.packed_q_pos = None
        local.packed_picks_meta = None


class DeepseekV41AttentionSelectionMixin:
    """Indexer scoring, compressed cache selection, and unified-graph tree methods."""

    def _verify_cache_rows(
        self, cache: Dsv41LayerCache, step: DeepseekV41AttentionStep, request: int, start: int, width: int,
        *, defer_writes: bool = False,
    ) -> list[Dsv41CacheRows]:
        swa = step.swa_table[request : request + 1]
        writes = [] if defer_writes else [swa_cache_rows(cache.swa, swa, start, width, cache.swa.shape[1])]
        if self.owns_compressor:
            assert cache.key is not None and cache.index is not None
            if not defer_writes:
                table = step.compressed_tables[self.compress_ratio][request : request + 1]
                writes.extend(
                    compressed_cache_rows(storage, table, start, width, self.compress_ratio)
                    for storage in (cache.key, cache.index)
                )
            if self.compress_ratio == 2:
                assert cache.compressor_kv is not None and cache.compressor_score is not None
                writes.extend(
                    pair_pool_rows(storage, swa, start, width, cache.swa.shape[1])
                    for storage in (cache.compressor_kv, cache.compressor_score)
                )
        return writes

    def _prepare_packed_selection(
        self,
        hidden: torch.Tensor,
        query_input: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        cache: Dsv41LayerCache,
        step: DeepseekV41AttentionStep,
    ) -> None:
        """Keep each branch's compressed tail private until the Q6 read."""
        tree = step.tree
        assert tree is not None
        for request, plan in enumerate(tree.requests):
            rows = slice(request * 6, (request + 1) * 6)
            for path, branch in enumerate(plan.paths):
                local = step.request_state[request] if path == 0 else step.side_state[request]
                inputs = plan.select(hidden[rows], path)
                normalized = plan.select(query_input[rows], path)
                pos = plan.select(positions[rows], path)
                if self.owns_compressor:
                    writes = self._verify_cache_rows(cache, step, request, plan.start, len(branch), defer_writes=True)
                    with tree.journal.stage(request, writes, path=path) as proposed:
                        self._publish_compressed(
                            inputs,
                            pos,
                            rope_table,
                            cache,
                            step.swa_table[request : request + 1],
                            step.compressed_tables[self.compress_ratio][request : request + 1],
                            local,
                            plan.start,
                            plan.start + len(branch),
                            pending=proposed,
                        )
                elif local.source_layer != self.source_layer:
                    raise RuntimeError("DSV4.1 reindex requires the current source layer's compressed keys")
                self._select_compressed(inputs, normalized, pos, rope_table, local, verify=True)

    def _attend_packed_tree(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        positions: torch.Tensor,
        cache: Dsv41LayerCache,
        step: DeepseekV41AttentionStep,
    ) -> torch.Tensor:
        """Read the shared prefix once and keep queries in Q6 input order."""
        tree = step.tree
        assert tree is not None
        views = []
        picks = []
        if self.compress_ratio:
            for request, plan in enumerate(tree.requests):
                main = step.request_state[request]
                side = main if plan.depth is None else step.side_state[request]
                for local in (main, side):
                    if local.source_layer != self.source_layer or local.keys is None or local.topk is None:
                        raise RuntimeError("DSV4.1 tree attention needs both matching compressed selections")
                    views.append(local.keys)
                    picks.append(local.topk)
        selection = (*views, *picks)
        packed = tree.packed
        window = self.cfg.window_size
        if packed is not None and packed.matches(self.source_layer, window, selection):
            rows, indices = packed.rows, packed.picks
            slots = ops.deepseek_v41_swa_verify_refresh_tree(cache.swa, key, step.swa_table, positions, window, rows)
        else:
            selected = [pick[-2:] if index % 2 else pick[:4] for index, pick in enumerate(picks)]
            rows, indices, slots = ops.deepseek_v41_swa_verify_read_tree(
                cache.swa, key, step.swa_table, positions, window, views, torch.cat(selected) if selected else None
            )
            tree.packed = Dsv41PackedTreeRows(self.source_layer, window, selection, rows, indices) if views else None
        result = self._sparse_attention(query, rows, indices)
        for request, (plan, values, slot) in enumerate(zip(tree.requests, key.split(6), slots.split(6), strict=True)):
            # Both branches start at the anchor and use the same logical slots.
            # Their values differ after the fork. Commit only the winner.
            for path, branch in enumerate(plan.paths):
                with tree.journal.stage(request, (), path=path) as proposed:
                    proposed.append((Dsv41SwaScatter(cache.swa, slot[: len(branch)]), plan.select(values, path)))
        return result

    def _paged_index_offsets(self, width: int, device: torch.device) -> torch.Tensor:
        cache = getattr(self, "_paged_idx_offsets", None)
        if cache is None:
            cache = {}
            self._paged_idx_offsets = cache
        key = (width, device)
        tensor = cache.get(key)
        if tensor is None:
            tensor = torch.arange(width, dtype=torch.int64, device=device).unsqueeze(0)
            cache[key] = tensor
        return tensor

    def _score_paged_bf16(
        self,
        index_query: torch.Tensor,
        index_cache: torch.Tensor,
        comp_table: torch.Tensor,
        weights: torch.Tensor,
        positions: torch.Tensor,
        committed: int,
        cand_mask: torch.Tensor | None,
        *,
        num_reqs: int,
    ) -> torch.Tensor:
        head_weights = weights if weights.dtype == torch.bfloat16 else weights.to(torch.bfloat16)
        scores = ops.deepseek_v41_sqmma_indexer_score_paged(
            index_query,
            index_cache,
            comp_table,
            head_weights,
            positions,
            committed,
            self.compress_ratio,
            cand_mask,
            num_reqs,
        )
        if scores is not None and scores.numel() > 0:
            return scores
        if num_reqs == 1:
            return ops.deepseek_v41_w6m_indexer_score_paged_cand_bf16(
                index_query,
                index_cache,
                comp_table,
                head_weights,
                positions,
                committed,
                self.compress_ratio,
                cand_mask,
            )
        per_req = index_query.size(0) // num_reqs
        chunks = []
        for req in range(num_reqs):
            rows = slice(req * per_req, (req + 1) * per_req)
            req_cand = None if cand_mask is None else cand_mask[rows]
            chunks.append(
                ops.deepseek_v41_w6m_indexer_score_paged_cand_bf16(
                    index_query[rows],
                    index_cache,
                    comp_table[req : req + 1],
                    head_weights[rows],
                    positions[rows],
                    committed,
                    self.compress_ratio,
                    req_cand,
                )
            )
        return torch.cat(chunks, dim=0)

    def _prepare_unified_graph_selection_paged(
        self,
        hidden: torch.Tensor,
        query_input: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        index_cache: torch.Tensor,
        step: DeepseekV41AttentionStep,
        capacity: VerifyGraphCapacity,
        batch: int,
        committed: int,
        keys: torch.Tensor | None,
        indices: torch.Tensor | None,
    ) -> None:
        comp_tables = step.compressed_tables[self.compress_ratio][:batch]
        if self.owns_compressor:
            assert keys is not None and indices is not None
            source_cache = step.caches[self.layer_id]
            assert source_cache.key is not None and source_cache.index is not None
            rows_per_req = 3 if self.compress_ratio == 2 else 6
            write_rows = capacity.compressed_write_rows.get(self.compress_ratio)
            if write_rows is None:
                starts = positions.view(batch, 6)[:, :1].to(torch.int64)
                if self.compress_ratio == 2:
                    starts = starts // 2
                write_rows = (starts + self._paged_index_offsets(rows_per_req, hidden.device)).reshape(-1)
                capacity.compressed_write_rows[self.compress_ratio] = write_rows
            ops.deepseek_v41_w6j_batched_paged_scatter_2caches(
                source_cache.index,
                comp_tables,
                indices.reshape(-1, indices.size(-1)),
                source_cache.key,
                comp_tables,
                keys.reshape(-1, keys.size(-1)),
                write_rows,
                1,
                batch,
                rows_per_req,
            )
            capacity.compressed_fused_layers += 1
            for req in range(batch):
                local = step.request_state[req]
                local.source_layer = self.layer_id
                local.candidates = None
                step.side_state[req].candidates = None

        candidate_source = self.cfg.candidate_source_layer_id
        blocks = (committed + self.cfg.candidate_block_size - 1) // self.cfg.candidate_block_size
        restricted = (
            candidate_source >= 0 and self.layer_id >= candidate_source and blocks > self.cfg.candidate_topk_blocks
        )
        if capacity.shard_indexer:
            import xllm_runtime

            k_cols = min(committed, self.cfg.index_topk)
            if batch <= 4:
                if batch == 1:
                    q_step, parts_per_req = 1, 6
                elif batch == 2:
                    q_step, parts_per_req = 2, 3
                else:
                    q_step, parts_per_req = 3, 2
                owner, part = divmod(self.cfg.tp_rank, parts_per_req)
                if owner < batch:
                    local = step.request_state[owner]
                    if local.source_layer != self.source_layer:
                        raise RuntimeError("DSV4.1 reindex requires the current source layer's compressed indices")
                    base = owner * 6 + part * q_step
                    sub_pos = positions[base : base + q_step]
                    index_query, weights = self._prepare_index_query_no_visible(
                        hidden[base : base + q_step], query_input[base : base + q_step], sub_pos, rope_table
                    )
                    req_table = comp_tables[owner : owner + 1]
                    cand_mask = local.candidates if (restricted and self.layer_id > candidate_source) else None
                    if restricted and self.layer_id > candidate_source and (
                        cand_mask is None or cand_mask.shape != (q_step, committed)
                    ):
                        raise RuntimeError("DSV4.1 reindex requires its matching CED candidate pool")
                    scores = self._score_paged_bf16(
                        index_query, index_cache, req_table, weights, sub_pos, committed, cand_mask, num_reqs=1
                    )
                    if (part * q_step + q_step) > 4:
                        hw = weights if weights.dtype == torch.bfloat16 else weights.to(torch.bfloat16)
                        ops.deepseek_v41_w8o_tree_2b_fix_idx_scores(
                            index_query,
                            index_cache,
                            req_table,
                            hw,
                            positions,
                            scores,
                            base,
                            q_step,
                            6,
                            self.compress_ratio,
                            committed,
                            owner,
                        )
                    if restricted and self.layer_id == candidate_source:
                        local.candidates = ops.deepseek_v41_indexer_candidates_native(
                            scores,
                            sub_pos,
                            self.cfg.candidate_topk_blocks,
                            self.cfg.candidate_block_size,
                            self.compress_ratio,
                        )
                    local_picks = ops.deepseek_v41_indexer_select_bf16(
                        scores, sub_pos, self.cfg.index_topk, cand_mask, self.compress_ratio
                    )
                else:
                    local_picks = torch.zeros((q_step, k_cols), dtype=torch.int32, device=hidden.device)
            else:
                reqs_per_rank = (batch + self.cfg.tp_size - 1) // self.cfg.tp_size
                q_step = reqs_per_rank * 6
                owner0 = self.cfg.tp_rank * reqs_per_rank
                active_reqs = max(0, min(reqs_per_rank, batch - owner0))
                if active_reqs > 0:
                    local = step.request_state[owner0]
                    for req_idx in range(owner0, owner0 + active_reqs):
                        if step.request_state[req_idx].source_layer != self.source_layer:
                            raise RuntimeError("DSV4.1 reindex requires the current source layer's compressed indices")
                    base = owner0 * 6
                    n_toks = active_reqs * 6
                    sub_pos = positions[base : base + n_toks]
                    index_query, weights = self._prepare_index_query_no_visible(
                        hidden[base : base + n_toks], query_input[base : base + n_toks], sub_pos, rope_table
                    )
                    req_table = comp_tables[owner0 : owner0 + active_reqs]
                    cand_mask = local.candidates if (restricted and self.layer_id > candidate_source) else None
                    if restricted and self.layer_id > candidate_source and (
                        cand_mask is None or cand_mask.shape != (n_toks, committed)
                    ):
                        raise RuntimeError("DSV4.1 reindex requires its matching CED candidate pool")
                    scores = self._score_paged_bf16(
                        index_query, index_cache, req_table, weights, sub_pos, committed, cand_mask, num_reqs=active_reqs
                    )
                    hw = weights if weights.dtype == torch.bfloat16 else weights.to(torch.bfloat16)
                    ops.deepseek_v41_w8o_tree_2b_fix_idx_scores(
                        index_query,
                        index_cache,
                        req_table,
                        hw,
                        positions,
                        scores,
                        base,
                        n_toks,
                        6,
                        self.compress_ratio,
                        committed,
                        owner0,
                    )
                    if restricted and self.layer_id == candidate_source:
                        local.candidates = ops.deepseek_v41_indexer_candidates_native(
                            scores,
                            sub_pos,
                            self.cfg.candidate_topk_blocks,
                            self.cfg.candidate_block_size,
                            self.compress_ratio,
                        )
                    active_picks = ops.deepseek_v41_indexer_select_bf16(
                        scores, sub_pos, self.cfg.index_topk, cand_mask, self.compress_ratio
                    )
                    if n_toks == q_step:
                        local_picks = active_picks
                    else:
                        pad = torch.zeros((q_step - n_toks, k_cols), dtype=torch.int32, device=hidden.device)
                        local_picks = torch.cat((active_picks, pad), dim=0)
                else:
                    local_picks = torch.zeros((q_step, k_cols), dtype=torch.int32, device=hidden.device)
            gathered = xllm_runtime.dsv41_b4q6_indexer_ipc_gather(local_picks.contiguous())
            capacity.packed_picks = gathered[: 6 * batch]
            return

        index_query, weights = self._prepare_index_query_no_visible(hidden, query_input, positions, rope_table)
        cand_mask = None
        if restricted and self.layer_id > candidate_source:
            req_cands = []
            for req in range(batch):
                cand = step.request_state[req].candidates
                if cand is None or cand.shape != (6, committed):
                    raise RuntimeError("DSV4.1 reindex requires its matching CED candidate pool")
                req_cands.append(cand)
            cand_mask = req_cands[0] if batch == 1 else torch.cat(req_cands, dim=0)
        scores = self._score_paged_bf16(
            index_query, index_cache, comp_tables, weights, positions, committed, cand_mask, num_reqs=batch
        )
        hw = weights if weights.dtype == torch.bfloat16 else weights.to(torch.bfloat16)
        ops.deepseek_v41_w8o_tree_2b_fix_idx_scores(
            index_query,
            index_cache,
            comp_tables,
            hw,
            positions,
            scores,
            0,
            batch * 6,
            6,
            self.compress_ratio,
            committed,
            0,
        )
        if restricted and self.layer_id == candidate_source:
            cands_all = ops.deepseek_v41_indexer_candidates_native(
                scores,
                positions,
                self.cfg.candidate_topk_blocks,
                self.cfg.candidate_block_size,
                self.compress_ratio,
            )
            for req in range(batch):
                step.request_state[req].candidates = cands_all[req * 6 : (req + 1) * 6]
        capacity.packed_picks = ops.deepseek_v41_indexer_select_bf16(
            scores, positions, self.cfg.index_topk, cand_mask, self.compress_ratio
        )

    def _prepare_unified_graph_selection(
        self,
        hidden: torch.Tensor,
        query_input: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        cache: Dsv41LayerCache,
        step: DeepseekV41AttentionStep,
        capacity: VerifyGraphCapacity,
    ) -> None:
        """Publish unified Q6 compressed tails and run layout-independent indexer selection."""
        tree = step.tree
        assert tree is not None
        batch = tree.num_requests
        committed = capacity.tokens // self.compress_ratio
        keys = indices = rope_starts = side_slots = None
        if self.owns_compressor:
            assert cache.key is not None and cache.index is not None
            if self.compress_ratio == 2:
                assert (
                    cache.compressor_kv is not None
                    and cache.compressor_score is not None
                    and self.compressor_kv_gate_fp32 is not None
                )
                if (
                    self.compressor_kv_gate_bf16 is not None
                    and hidden.device.type == "musa"
                    and hidden.dtype == torch.bfloat16
                    and 0 < hidden.size(0) <= 384
                ):
                    projected = ops.deepseek_v4_gate_bf16_fp32(hidden, self.compressor_kv_gate_bf16, None, "gemm_ops")
                else:
                    projected = torch.nn.functional.linear(hidden.float(), self.compressor_kv_gate_fp32)
                latent, rope_starts, side_slots, park_staged, park_slots = (
                    ops.deepseek_v41_pair_pool_unified_q6_norm(
                        projected,
                        positions,
                        step.swa_table,
                        cache.compressor_kv,
                        cache.compressor_score,
                        self.compressor_norm.weight,
                        self.compressor_norm.eps,
                        cache.swa.size(1),
                    )
                )
                index = self.index_k_norm(DeepseekV41AttentionSelectionMixin._project_index_key(self, latent))
                flat_starts = rope_starts.reshape(-1)
                indices = ops.deepseek_v41_rope_fp4_quant(index.contiguous(), flat_starts, rope_table, 32, False).view(
                    batch, 3, -1
                )
                keys = ops.deepseek_v41_rope_fp4_quant(latent.contiguous(), flat_starts, rope_table, 16, True).view(
                    batch, 3, -1
                )
            else:
                latent = self.compressor_norm(self.compressor_kv(hidden).to(dtype=hidden.dtype))
                index = self.index_k_norm(DeepseekV41AttentionSelectionMixin._project_index_key(self, latent))
                indices = ops.deepseek_v41_rope_fp4_quant(index.contiguous(), positions, rope_table, 32, False).view(
                    batch, 6, -1
                )
                keys = ops.deepseek_v41_rope_fp4_quant(latent.contiguous(), positions, rope_table, 16, True).view(
                    batch, 6, -1
                )
                rope_starts = positions.view(batch, 6)
                side_slots = positions.new_zeros((batch,), dtype=torch.int64)
                park_staged = park_slots = None
            capacity.staged_compressed.append(
                StagedCompressedLayer(
                    self.compress_ratio,
                    cache.key,
                    cache.index,
                    keys,
                    indices,
                    rope_starts,
                    cache.compressor_kv,
                    cache.compressor_score,
                    park_staged,
                    park_slots,
                )
            )
            capacity.source_tails[self.layer_id] = (keys, side_slots)

        if getattr(self, "_use_paged_sqmma_decode", False) and (
            hidden.device.type == "musa" or getattr(self, "_force_paged_sqmma_for_test", False)
        ):
            caches = getattr(step, "caches", None)
            source_cache = caches[self.source_layer] if caches is not None else None
            if (
                source_cache is not None
                and source_cache.index is not None
                and source_cache.index.ndim == 3
                and source_cache.index.dtype == torch.bfloat16
                and source_cache.index.size(2) == 128
                and (source_cache.index.size(1) % 64) == 0
            ):
                self._prepare_unified_graph_selection_paged(
                    hidden,
                    query_input,
                    positions,
                    rope_table,
                    source_cache.index,
                    step,
                    capacity,
                    batch,
                    committed,
                    keys,
                    indices,
                )
                return
        raise RuntimeError(
            "Unified Q6 graph selection requires paged BF16 index cache (_use_paged_sqmma_decode=True)"
        )

    def _attend_unified_graph_tree(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        positions: torch.Tensor,
        cache: Dsv41LayerCache,
        step: DeepseekV41AttentionStep,
        capacity: VerifyGraphCapacity,
    ) -> torch.Tensor:
        """Read SWA and directly paged compressed keys for unified Q6 graph replay."""
        tree = step.tree
        assert tree is not None
        window = self.cfg.window_size
        fuse_swa = (
            getattr(self, "_w9k_fuse_swa_scatter", False)
            and cache.swa.is_contiguous()
            and cache.swa.shape[1] * step.swa_table.shape[1] >= window + 6
        )
        if self.compress_ratio == 0:
            if fuse_swa:
                rows, indices, slots = ops.deepseek_v41_swa_verify_read_tree_paged(
                    cache.swa, key, step.swa_table, positions, window, fuse_branch_a_scatter=True
                )
            else:
                rows, indices, slots = ops.deepseek_v41_swa_verify_read_tree_paged(
                    cache.swa, key, step.swa_table, positions, window
                )
        else:
            tail_keys, side_slots = capacity.source_tails[self.source_layer]
            picks = capacity.packed_picks
            assert picks is not None
            selection = (tail_keys, side_slots, picks)
            packed = tree.packed
            if packed is not None and packed.matches(self.source_layer, window, selection):
                rows, indices = packed.rows, packed.picks
                if fuse_swa:
                    slots = ops.deepseek_v41_swa_verify_refresh_tree(
                        cache.swa, key, step.swa_table, positions, window, rows, fuse_branch_a_scatter=True
                    )
                else:
                    slots = ops.deepseek_v41_swa_verify_refresh_tree(
                        cache.swa, key, step.swa_table, positions, window, rows
                    )
            else:
                source_cache = step.caches[self.source_layer]
                assert source_cache.key is not None
                if fuse_swa:
                    rows, indices, slots = ops.deepseek_v41_swa_verify_read_tree_paged(
                        cache.swa,
                        key,
                        step.swa_table,
                        positions,
                        window,
                        source_cache.key,
                        step.compressed_tables[self.compress_ratio],
                        tail_keys,
                        side_slots,
                        picks,
                        self.compress_ratio,
                        capacity.tokens // self.compress_ratio,
                        fuse_branch_a_scatter=True,
                    )
                else:
                    rows, indices, slots = ops.deepseek_v41_swa_verify_read_tree_paged(
                        cache.swa,
                        key,
                        step.swa_table,
                        positions,
                        window,
                        source_cache.key,
                        step.compressed_tables[self.compress_ratio],
                        tail_keys,
                        side_slots,
                        picks,
                        self.compress_ratio,
                        capacity.tokens // self.compress_ratio,
                    )
                tree.packed = Dsv41PackedTreeRows(self.source_layer, window, selection, rows, indices)
        if fuse_swa:
            capacity.swa_fused_layers += 1
        result = self._sparse_attention(query, rows, indices)
        capacity.staged_swa.append(StagedSwaLayer(cache.swa, slots, key))
        return result


    def _index_head_weights(self, hidden: torch.Tensor) -> torch.Tensor:
        rows, width = hidden.shape
        weight = self.index_weights_proj.weight
        if hidden.dtype == torch.bfloat16 and weight.dtype == hidden.dtype:
            if self._index_head_gemv and 0 < rows <= 8 and width % 8 == 0:
                return ops.deepseek_v41_index_projection(hidden, weight, True)
            if 6 < rows <= self._index_head_wmma_limit and width % 32 == 0 and weight.size(0) % 16 == 0:
                return ops.deepseek_v41_index_projection(hidden, weight, False)
        return self.index_weights_proj(hidden)

    def _project_index_key(self, latent: torch.Tensor) -> torch.Tensor:
        rows, width = latent.shape
        weight = getattr(self.index_wk, "weight", None)
        if (
            getattr(self, "_fast_idx_key", False)
            and isinstance(weight, torch.Tensor)
            and latent.device.type == "musa"
            and latent.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
        ):
            if 0 < rows <= 8 and width % 8 == 0:
                return ops.deepseek_v41_index_projection(latent, weight, True)
            if 8 < rows <= 384 and width % 32 == 0 and weight.size(0) % 16 == 0:
                return ops.deepseek_v41_index_projection(latent, weight, False)
        return self.index_wk(latent)

    def _project_index_query(self, query_input: torch.Tensor) -> torch.Tensor:
        if (
            getattr(self, "_w9s_idx_qb", False)
            and 0 < query_input.size(0) <= 16
            and query_input.device.type == "musa"
            and query_input.dtype == torch.bfloat16
            and self.index_wq_b.weight.size(0) % 64 == 0
            and self.index_wq_b.weight.size(1) % 64 == 0
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_w9s_sqmma_idx_qb_bf16")
        ):
            if "W9S_SQMMA_IDX_QB" not in _LOGGED_ATTN_MARKERS:
                _LOGGED_ATTN_MARKERS.add("W9S_SQMMA_IDX_QB")
                logger.info(f"V41_PY_W9S_SQMMA_IDX_QB_ACTIVE rows={query_input.size(0)}")
            return ops.deepseek_v41_w9s_sqmma_idx_qb_bf16(query_input, self.index_wq_b.weight)
        return self.index_wq_b(query_input)

    def _prepare_index_query_no_visible(
        self,
        hidden: torch.Tensor,
        query_input: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        index_query = self._project_index_query(query_input).view(
            positions.numel(), self.cfg.index_n_heads, self.cfg.index_head_dim
        )
        index_query = ops.deepseek_v41_rope_fp4_quant(index_query.contiguous(), positions, rope_table, 32, False)
        weights = self._index_head_weights(hidden)
        return index_query, weights

    def _prepare_index_query(
        self,
        hidden: torch.Tensor,
        query_input: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        committed: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        visible = ((positions + 1) // self.compress_ratio).clamp(0, committed).to(torch.int32)
        index_query, weights = self._prepare_index_query_no_visible(hidden, query_input, positions, rope_table)
        return index_query, weights, visible

    def _score_and_select(
        self,
        prepared: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        local: Dsv41RequestAttentionState,
        candidate_state: Dsv41RequestAttentionState,
        *,
        verify: bool,
        query_rows: slice | None = None,
    ) -> torch.Tensor:
        if local.indices is None:
            raise RuntimeError("DSV4.1 selection requires the published index projection")
        keys = local.indices
        committed = keys.shape[0]
        index_query, weights, visible = prepared
        selected_positions = positions if query_rows is None else positions[query_rows]
        if query_rows is not None:
            index_query = index_query[query_rows]
            weights = weights[query_rows]
            visible = visible[query_rows]
        candidate_source = self.cfg.candidate_source_layer_id
        blocks = (committed + self.cfg.candidate_block_size - 1) // self.cfg.candidate_block_size
        restricted = (
            candidate_source >= 0 and self.layer_id >= candidate_source and blocks > self.cfg.candidate_topk_blocks
        )
        if (
            restricted
            and self.layer_id > candidate_source
            and (
                candidate_state.candidates is None
                or candidate_state.candidates.shape != (selected_positions.numel(), committed)
            )
        ):
            raise RuntimeError("DSV4.1 reindex requires its matching CED candidate pool")
        score = ops.deepseek_v41_verify_score if verify else ops.deepseek_v41_indexer_score
        tile_rows = max(1, _SCORE_TILE_BYTES // (4 * committed))
        selected = []
        candidate_tiles = []
        for start in range(0, selected_positions.numel(), tile_rows):
            rows = slice(start, start + tile_rows)
            q_tile = index_query[rows]
            scores = score(
                q_tile,
                keys,
                weights[rows],
                selected_positions[rows],
                committed,
                self.compress_ratio,
                visible[rows],
            )
            candidates = candidate_state.candidates[rows] if restricted and self.layer_id > candidate_source else None
            if restricted and self.layer_id == candidate_source:
                candidate_tiles.append(
                    ops.deepseek_v41_indexer_candidates_native(
                        scores, visible[rows], self.cfg.candidate_topk_blocks, self.cfg.candidate_block_size
                    )
                )
            # For Q<=64 on MUSA non-verify prefill, ops.deepseek_v41_indexer_score
            # always runs Triton indexer_score whose outputs are BF16-rounded FP32,
            # so the 1024-thread smem BF16 select kernel is bit-exact and ~7.8x faster.
            select_fn = (
                ops.deepseek_v41_indexer_select_bf16
                if (not verify and q_tile.device.type == "musa" and q_tile.size(0) <= 64)
                else ops.deepseek_v41_indexer_select
            )
            selected.append(select_fn(scores, visible[rows], self.cfg.index_topk, candidates))
        topk = selected[0] if len(selected) == 1 else torch.cat(selected, dim=0)
        if candidate_tiles:
            candidate_state.candidates = (
                candidate_tiles[0] if len(candidate_tiles) == 1 else torch.cat(candidate_tiles, dim=0)
            )
        return topk

    def _select_compressed(
        self,
        hidden: torch.Tensor,
        query_input: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        local: Dsv41RequestAttentionState,
        *,
        verify: bool,
        query_rows: slice | None = None,
        allow_tp8_shard: bool = False,
    ) -> None:
        if local.indices is None:
            raise RuntimeError("DSV4.1 selection requires the published index projection")
        orig_n = hidden.size(0)
        world = self.cfg.tp_size
        if (
            allow_tp8_shard
            and not verify
            and query_rows is None
            and getattr(self, "_prefill_tp8_indexer", False)
            and world == 8
            and self.layer_id > self.cfg.candidate_source_layer_id
            and orig_n >= 64
        ):
            padded_n = ((orig_n + world - 1) // world) * world
            pad_n = padded_n - orig_n
            lrows = padded_n // world
            r0 = self.cfg.tp_rank * lrows
            if pad_n:
                p_hidden = torch.cat((hidden, hidden[-1:].expand(pad_n, -1)), dim=0)
                p_query_input = torch.cat((query_input, query_input[-1:].expand(pad_n, -1)), dim=0)
                p_positions = torch.cat((positions, positions[-1:].expand(pad_n)), dim=0)
                p_candidates = (
                    torch.cat((local.candidates, local.candidates[-1:].expand(pad_n, -1)), dim=0)
                    if local.candidates is not None
                    else None
                )
            else:
                p_hidden, p_query_input, p_positions, p_candidates = (
                    hidden,
                    query_input,
                    positions,
                    local.candidates,
                )
            l_hidden = p_hidden.narrow(0, r0, lrows).contiguous()
            l_query_input = p_query_input.narrow(0, r0, lrows).contiguous()
            l_positions = p_positions.narrow(0, r0, lrows).contiguous()
            l_candidates = p_candidates.narrow(0, r0, lrows).contiguous() if p_candidates is not None else None
            cand_state = Dsv41RequestAttentionState(
                source_layer=local.source_layer,
                keys=local.keys,
                indices=local.indices,
                candidates=l_candidates,
            )
            prepared = self._prepare_index_query(l_hidden, l_query_input, l_positions, rope_table, local.indices.shape[0])
            l_topk = self._score_and_select(prepared, l_positions, local, cand_state, verify=False).contiguous()
            used_ipc_ag = False
            if l_topk.device.type == "musa":
                gathered = communication.try_ipc_allgather(l_topk, world_size=world, max_bytes=_IPC_TOPK_AG_MAX_BYTES)
                if gathered is not None:
                    full_topk = gathered.reshape(padded_n, l_topk.size(1))
                    used_ipc_ag = True
                else:
                    full_topk = l_topk.new_empty((padded_n, l_topk.size(1)))
                    torch.distributed.all_gather_into_tensor(
                        full_topk, l_topk, group=communication.tp_group(l_topk.device)
                    )
            else:
                full_topk = communication.tp_all_gather(l_topk, dim=0, world_size=world)
            local.topk = full_topk[:orig_n].contiguous() if pad_n else full_topk
            _clear_prefill_cache(local, clear_rows=False, clear_picks=True)
            if "W6C_PREFILL_TP8_INDEXER" not in _LOGGED_ATTN_MARKERS:
                _LOGGED_ATTN_MARKERS.add("W6C_PREFILL_TP8_INDEXER")
                logger.info(
                    f"V41_PY_W6C_PREFILL_TP8_INDEXER_ACTIVE layer={self.layer_id} "
                    f"rows={orig_n} lrows={lrows} ipc_ag={int(used_ipc_ag)}"
                )
            return
        prepared = self._prepare_index_query(hidden, query_input, positions, rope_table, local.indices.shape[0])
        local.topk = self._score_and_select(prepared, positions, local, local, verify=verify, query_rows=query_rows)
        _clear_prefill_cache(local, clear_rows=False, clear_picks=True)

    def _sparse_attention(self, query: torch.Tensor, keys: torch.Tensor, picks: torch.Tensor) -> torch.Tensor:
        if picks.dtype == torch.int32 and picks.shape[1] % 64 == 0:
            apply = ops.deepseek_v41_mate_sparse_attention_prepared
        else:
            apply = ops.deepseek_v41_mate_sparse_attention
        sink, library = self.sink, self.library_path
        if query.size(1) != self.n_heads:
            sink = self.sink.narrow(0, self.cfg.tp_rank * 8, 8)
            library = self._verify_library
        if query.device.type == "musa" and query.size(0) <= 65536:
            return apply(query, keys, picks, sink, self.scale, library)
        output = [
            apply(q_tile, keys, picks_tile, sink, self.scale, library)
            for q_tile, picks_tile in zip(query.split(_MATE_QUERY_TILE), picks.split(_MATE_QUERY_TILE), strict=True)
        ]
        return output[0] if len(output) == 1 else torch.cat(output, dim=0)
