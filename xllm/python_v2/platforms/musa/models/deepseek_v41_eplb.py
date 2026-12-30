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

"""Online EPLB, hot-expert redundant replication, and decode UE-LB for DeepSeek-V4.1 MXFP4.

Design invariants:
  - 100% lossless & mathematically equivalent: every routed (token, k) selecting
    logical expert `g` is evaluated by EXACTLY ONE physical replica holding
    bit-identical MXFP4 weights `(expert_gate_up, expert_gate_up_res,
    expert_gate_up_epi, expert_down, expert_down_res, expert_down_epi)`.
  - 100% deterministic & MUSA-Graph safe:
      * Weight tensors are expanded ONCE inside `load_weights` from E_base=48
        to E_phys=48+R (R <= 16 so E_phys <= 64 fits every MP31 kernel fast path
        including fp4_fused_1pass_prep_quant_scatter and fp4_v4_fast).
      * Physical ID space [0, ep_size * E_phys) stays fixed forever with rank r
        owning [r * E_phys, (r + 1) * E_phys), so existing `first_expert` and
        `experts_per_rank` kernel contracts work with zero C++ changes.
      * Runtime rebalances run strictly outside MUSA Graph capture, migrate
        weights IN-PLACE via `dist.all_to_all_single` (preserving all tensor
        addresses), update fixed-address GPU lookup tables in-place, and never
        call `empty_cache()` after graph capture.
  - Decode zero-duplicate-weight-load UE-LB (`XLLM_DSV41_EPLB_DECODE_MODE=uelb`):
    maps all tokens of each unique logical expert in a decode batch to a single
    physical replica on the least-loaded EP rank, preventing HBM weight-read
    amplification on small/medium decode batches while reducing active-expert
    straggler skew.
  - Zero impact on W4A8 (`1017-W4AFP8-mt`), DSpark draft (`128` experts), or
    when `XLLM_DSV41_EPLB=0`.
"""

from __future__ import annotations

import json
import os
import time
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.nn as nn

from scripts.logger import logger
from xllm.python_v2.platforms.musa.models.deepseek_v41_config import (
    parse_bool_env,
)
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed

if TYPE_CHECKING:
    from xllm.python_v2.platforms.musa.models.deepseek_v41_moe import DeepseekV41MoE

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


_WARMED_TRITON_KEYS: set[tuple[int, int, int, int, int, int]] = set()


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        logger.warning(f"Ignoring invalid integer env {name}={raw!r}; using default={default}")
        return default


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        logger.warning(f"Ignoring invalid float env {name}={raw!r}; using default={default}")
        return default


def eplb_enabled() -> bool:
    return parse_bool_env("XLLM_DSV41_EPLB", False)


def eplb_profile_dir() -> str:
    return os.getenv("XLLM_DSV41_EPLB_PROFILE_DIR", "").strip()


def _is_stream_capturing(device: torch.device) -> bool:
    if device.type != "musa":
        return False
    is_cap = getattr(torch.musa, "is_current_stream_capturing", None)
    if callable(is_cap) and bool(is_cap()):
        return True
    try:
        return bool(distributed._is_graph_capturing(device))
    except Exception:
        return False


def _is_capture_or_startup(device: torch.device) -> bool:
    if _is_stream_capturing(device):
        return True
    try:
        if distributed._is_graph_warmup():
            return True
    except Exception:
        pass
    try:
        from xllm.python_v2.platforms.musa import deepseek_v41_verify_replay as vr

        if bool(vr._STARTUP_CAPTURE.get()):
            return True
    except Exception:
        pass
    return False


def _get_ep_process_group(device: torch.device) -> dist.ProcessGroup | None:
    grp = distributed.named_group("moe_ep", device)
    if grp is not None:
        return grp
    grp = distributed.named_group("tp", device)
    if grp is not None:
        return grp
    if dist.is_available() and dist.is_initialized():
        return dist.group.WORLD
    return None


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["total_routes", "valid_routes", "tok_offset"])
    def _eplb_hash_remap_and_count_kernel(
        topk_in_ptr,
        topk_out_ptr,
        rep_table_ptr,
        rep_count_ptr,
        hist_ptr,
        total_routes,
        valid_routes,
        tok_offset,
        TOPK: tl.constexpr,
        G: tl.constexpr,
        MAX_REP: tl.constexpr,
        DO_COUNT: tl.constexpr,
        COUNT_STRIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_routes
        g = tl.load(topk_in_ptr + offs, mask=mask, other=-1).to(tl.int32)
        in_valid = mask & (offs < valid_routes) & (g >= 0) & (g < G)
        g_safe = tl.where(in_valid, g, 0)
        if DO_COUNT:
            if COUNT_STRIDE == 1:
                tl.atomic_add(hist_ptr + g_safe, 1, mask=in_valid)
            elif (pid % COUNT_STRIDE) == 0:
                tl.atomic_add(hist_ptr + g_safe, 1, mask=in_valid)
        c = tl.load(rep_count_ptr + g_safe, mask=in_valid, other=1)
        c_safe = tl.maximum(c, 1)
        tok = (offs // TOPK) + tok_offset
        ridx = (tok + (tok >> 5) + g_safe) % c_safe
        ridx = tl.where(c > 1, ridx, 0)
        phys = tl.load(rep_table_ptr + g_safe * MAX_REP + ridx, mask=in_valid, other=-1)
        out_val = tl.where(in_valid, phys, -1).to(tl.int64)
        tl.store(topk_out_ptr + offs, out_val, mask=mask)

    @triton.jit(do_not_specialize=["total_routes", "valid_routes"])
    def _eplb_primary_remap_and_count_kernel(
        topk_in_ptr,
        topk_out_ptr,
        primary_phy_ptr,
        hist_ptr,
        total_routes,
        valid_routes,
        G: tl.constexpr,
        DO_COUNT: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_routes
        g = tl.load(topk_in_ptr + offs, mask=mask, other=-1).to(tl.int32)
        in_valid = mask & (offs < valid_routes) & (g >= 0) & (g < G)
        g_safe = tl.where(in_valid, g, 0)
        if DO_COUNT:
            tl.atomic_add(hist_ptr + g_safe, 1, mask=in_valid)
        phys = tl.load(primary_phy_ptr + g_safe, mask=in_valid, other=-1)
        out_val = tl.where(in_valid, phys, -1).to(tl.int64)
        tl.store(topk_out_ptr + offs, out_val, mask=mask)

    @triton.jit(do_not_specialize=["total_routes", "valid_routes"])
    def _eplb_uelb_mark_kernel(
        topk_in_ptr,
        seen_ptr,
        hist_ptr,
        total_routes,
        valid_routes,
        G: tl.constexpr,
        DO_COUNT: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_routes
        g = tl.load(topk_in_ptr + offs, mask=mask, other=-1).to(tl.int32)
        in_valid = mask & (offs < valid_routes) & (g >= 0) & (g < G)
        g_safe = tl.where(in_valid, g, 0)
        tl.store(seen_ptr + g_safe, 1, mask=in_valid)
        if DO_COUNT:
            tl.atomic_add(hist_ptr + g_safe, 1, mask=in_valid)

    @triton.jit
    def _eplb_uelb_assign_kernel(
        seen_ptr,
        chosen_ptr,
        primary_phy_ptr,
        primary_rank_ptr,
        multi_experts_ptr,
        rep_table_ptr,
        rep_count_ptr,
        G: tl.constexpr,
        G_PAD: tl.constexpr,
        EP_SIZE: tl.constexpr,
        E_PHYS: tl.constexpr,
        MAX_REP: tl.constexpr,
        MAX_MULTI: tl.constexpr,
    ) -> None:
        e = tl.arange(0, G_PAD)
        e_mask = e < G
        seen = tl.load(seen_ptr + e, mask=e_mask, other=0)
        p_phy = tl.load(primary_phy_ptr + e, mask=e_mask, other=-1)
        p_rank = tl.load(primary_rank_ptr + e, mask=e_mask, other=-1)
        tl.store(chosen_ptr + e, p_phy, mask=e_mask)

        r_arange = tl.arange(0, EP_SIZE)
        s_arange = tl.arange(0, MAX_REP)
        active_single = e_mask & (seen != 0) & (p_rank >= 0)
        rank_act = tl.sum(
            (active_single[:, None] & (p_rank[:, None] == r_arange[None, :])).to(tl.int32),
            axis=0,
        )

        inf_key = 0x3FFFFFFF
        for i in range(MAX_MULTI):
            g_m = tl.load(multi_experts_ptr + i)
            valid_g = (g_m >= 0) & (g_m < G)
            g_safe = tl.where(valid_g, g_m, 0)
            seen_m = tl.load(seen_ptr + g_safe, mask=valid_g, other=0)
            active_m = valid_g & (seen_m != 0)

            c_m = tl.load(rep_count_ptr + g_safe, mask=active_m, other=0)
            slot_valid = active_m & (s_arange < c_m)
            cand_phy = tl.load(
                rep_table_ptr + g_safe * MAX_REP + s_arange,
                mask=slot_valid,
                other=-1,
            )
            cand_r = tl.where(slot_valid & (cand_phy >= 0), cand_phy // E_PHYS, -1)
            match = cand_r[:, None] == r_arange[None, :]
            cand_load = tl.sum(tl.where(match, rank_act[None, :], 0), axis=1)
            cand_key = tl.where(
                slot_valid & (cand_phy >= 0),
                cand_load * 1024 + cand_phy,
                inf_key,
            )
            best_key = tl.min(cand_key, axis=0)
            best_phy = best_key & 1023
            best_r = best_phy // E_PHYS
            has_best = active_m & (best_key < inf_key)
            tl.store(chosen_ptr + g_safe, best_phy, mask=has_best)
            rank_act = tl.where(has_best & (r_arange == best_r), rank_act + 1, rank_act)

        # Clean seen buffer back to all zeros for the next step (zero extra memset kernel).
        tl.store(seen_ptr + e, 0, mask=e_mask)

    @triton.jit(do_not_specialize=["total_routes", "valid_routes"])
    def _eplb_uelb_gather_kernel(
        topk_in_ptr,
        topk_out_ptr,
        chosen_ptr,
        total_routes,
        valid_routes,
        G: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_routes
        g = tl.load(topk_in_ptr + offs, mask=mask, other=-1).to(tl.int32)
        in_valid = mask & (offs < valid_routes) & (g >= 0) & (g < G)
        g_safe = tl.where(in_valid, g, 0)
        phys = tl.load(chosen_ptr + g_safe, mask=in_valid, other=-1)
        out_val = tl.where(in_valid, phys, -1).to(tl.int64)
        tl.store(topk_out_ptr + offs, out_val, mask=mask)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _warmup_eplb_triton_kernels(
    device: torch.device,
    *,
    G: int,
    topk: int,
    ep_size: int,
    e_phys: int,
    max_rep: int,
    max_multi: int,
) -> None:
    if not _HAS_TRITON or device.type != "musa":
        return
    dev_idx = 0 if device.index is None else int(device.index)
    key = (dev_idx, G, topk, ep_size, e_phys, max_multi)
    if key in _WARMED_TRITON_KEYS:
        return
    _WARMED_TRITON_KEYS.add(key)

    from xllm.python_v2.platforms.musa.ops.triton.deepseek_v41.common import compile_without_launch

    g_pad = _next_pow2(G)
    dummy_in = torch.empty((16, topk), dtype=torch.int64, device=device)
    dummy_out = torch.empty((16, topk), dtype=torch.int64, device=device)
    dummy_rep_tbl = torch.empty((G, max_rep), dtype=torch.int32, device=device)
    dummy_rep_cnt = torch.empty((G,), dtype=torch.int32, device=device)
    dummy_hist = torch.empty((G,), dtype=torch.int32, device=device)
    dummy_p_phy = torch.empty((G,), dtype=torch.int32, device=device)
    dummy_p_rank = torch.empty((G,), dtype=torch.int32, device=device)
    dummy_seen = torch.empty((G,), dtype=torch.int32, device=device)
    dummy_chosen = torch.empty((G,), dtype=torch.int32, device=device)
    dummy_multi = torch.empty((max(1, max_multi),), dtype=torch.int32, device=device)

    for do_count in (0, 1):
        for c_stride in ((1,) if do_count == 0 else (1, 16)):
            compile_without_launch(
                _eplb_hash_remap_and_count_kernel,
                (1, 1, 1),
                (dummy_in, dummy_out, dummy_rep_tbl, dummy_rep_cnt, dummy_hist, 16 * topk, 16 * topk, 0),
                TOPK=topk,
                G=G,
                MAX_REP=max_rep,
                DO_COUNT=do_count,
                COUNT_STRIDE=c_stride,
                BLOCK=256,
            )
        compile_without_launch(
            _eplb_primary_remap_and_count_kernel,
            (1, 1, 1),
            (dummy_in, dummy_out, dummy_p_phy, dummy_hist, 16 * topk, 16 * topk),
            G=G,
            DO_COUNT=do_count,
            BLOCK=256,
        )
        if max_multi > 0:
            compile_without_launch(
                _eplb_uelb_mark_kernel,
                (1, 1, 1),
                (dummy_in, dummy_seen, dummy_hist, 16 * topk, 16 * topk),
                G=G,
                DO_COUNT=do_count,
                BLOCK=256,
            )
    if max_multi > 0:
        compile_without_launch(
            _eplb_uelb_assign_kernel,
            (1, 1, 1),
            (
                dummy_seen,
                dummy_chosen,
                dummy_p_phy,
                dummy_p_rank,
                dummy_multi,
                dummy_rep_tbl,
                dummy_rep_cnt,
            ),
            G=G,
            G_PAD=g_pad,
            EP_SIZE=ep_size,
            E_PHYS=e_phys,
            MAX_REP=max_rep,
            MAX_MULTI=max_multi,
        )
        compile_without_launch(
            _eplb_uelb_gather_kernel,
            (1, 1, 1),
            (dummy_in, dummy_out, dummy_chosen, 16 * topk, 16 * topk),
            G=G,
            BLOCK=256,
        )


def compute_balanced_placement(
    counts: list[float],
    cur_slot_of: list[list[int]],
    ep_size: int,
    e_phys: int,
) -> tuple[list[list[int]], list[list[int]], float, float]:
    """Compute deterministic replica counts + distinct-rank LPT placement.

    Args:
        counts: length-G non-negative expert route counts.
        cur_slot_of: [ep_size][e_phys] current logical expert ID per (rank, slot), or -1.
        ep_size: number of EP ranks (e.g. 8).
        e_phys: physical slots per rank (e.g. 48 + R).

    Returns:
        (new_slot_of, rep_phys_ids, cur_skew, new_skew)
        where:
          new_slot_of[r][slot] = logical expert g in [0, G)
          rep_phys_ids[g] = sorted list of physical IDs (r * e_phys + slot) for g
    """
    G = len(counts)
    total_slots = ep_size * e_phys
    if total_slots < G:
        raise ValueError(f"total_slots={total_slots} < G={G}")

    total_load = float(sum(counts))
    if total_load <= 0.0:
        rep_phys: list[list[int]] = [[] for _ in range(G)]
        for r in range(ep_size):
            for s, g in enumerate(cur_slot_of[r]):
                if 0 <= g < G:
                    rep_phys[g].append(r * e_phys + s)
        return [list(row) for row in cur_slot_of], rep_phys, 1.0, 1.0

    # Measure current rank loads and skew
    cur_owners: list[set[int]] = [set() for _ in range(G)]
    for r in range(ep_size):
        for g in cur_slot_of[r]:
            if 0 <= g < G:
                cur_owners[g].add(r)

    cur_rank_load = [0.0] * ep_size
    for g in range(G):
        c_cur = len(cur_owners[g])
        if c_cur > 0 and counts[g] > 0.0:
            share = counts[g] / float(c_cur)
            for r in cur_owners[g]:
                cur_rank_load[r] += share
    mean_load = total_load / float(ep_size)
    cur_skew = max(cur_rank_load) / mean_load if mean_load > 0.0 else 1.0

    # Step A: Greedy replica allocation (argmax counts[g] / c[g], capped at ep_size)
    c = [1] * G
    extra = total_slots - G
    if extra > 0:
        for _ in range(extra):
            best_g = -1
            best_val = -1.0
            for g in range(G):
                if c[g] < ep_size:
                    val = counts[g] / float(c[g])
                    if val > best_val:
                        best_val = val
                        best_g = g
            if best_g < 0:
                break
            c[best_g] += 1

    # Step B: Cardinality-constrained LPT packing with strict distinct-rank guarantee
    rank_load = [0.0] * ep_size
    rank_experts: list[list[int]] = [[] for _ in range(ep_size)]

    full_rep = [g for g in range(G) if c[g] == ep_size]
    multi_rep = [g for g in range(G) if 2 <= c[g] < ep_size]
    single_rep = [g for g in range(G) if c[g] == 1]

    multi_rep.sort(key=lambda g: (-(counts[g] / float(c[g])), -c[g], g))
    single_rep.sort(key=lambda g: (-counts[g], g))

    for g in full_rep:
        share = counts[g] / float(ep_size)
        for r in range(ep_size):
            rank_experts[r].append(g)
            rank_load[r] += share

    # Track remaining max multi_rep cardinality for strict feasibility on arbitrary shapes.
    max_rem_k = [0] * (len(multi_rep) + 1)
    for idx in range(len(multi_rep) - 1, -1, -1):
        max_rem_k[idx] = max(c[multi_rep[idx]], max_rem_k[idx + 1])

    for idx, g in enumerate(multi_rep):
        k = c[g]
        share = counts[g] / float(k)
        elig = [r for r in range(ep_size) if len(rank_experts[r]) < e_phys]
        if len(elig) < k:
            raise RuntimeError(f"Infeasible multi_rep placement: elig={len(elig)} < k={k}")
        next_k = max_rem_k[idx + 1]
        # Avoid filling a rank to capacity if doing so would leave < next_k non-full ranks.
        non_last = [r for r in elig if len(rank_experts[r]) < e_phys - 1]
        at_last = [r for r in elig if len(rank_experts[r]) == e_phys - 1]
        max_can_fill = max(0, len(elig) - next_k)
        if next_k > 0 and len(at_last) > max_can_fill:
            # Must use at least (k - max_can_fill) from non_last.
            non_last.sort(
                key=lambda r: (
                    round(rank_load[r], 4),
                    len(rank_experts[r]),
                    0 if r in cur_owners[g] else 1,
                    r,
                )
            )
            at_last.sort(
                key=lambda r: (
                    round(rank_load[r], 4),
                    0 if r in cur_owners[g] else 1,
                    r,
                )
            )
            chosen = non_last[:k]
            if len(chosen) < k:
                chosen.extend(at_last[: k - len(chosen)])
        else:
            elig.sort(
                key=lambda r: (
                    round(rank_load[r], 4),
                    len(rank_experts[r]),
                    0 if r in cur_owners[g] else 1,
                    r,
                )
            )
            chosen = elig[:k]
        for r in chosen:
            rank_experts[r].append(g)
            rank_load[r] += share

    for g in single_rep:
        share = counts[g]
        elig = [r for r in range(ep_size) if len(rank_experts[r]) < e_phys]
        if not elig:
            raise RuntimeError("Infeasible single_rep placement: no rank with free slots")
        min_l = min(rank_load[r] for r in elig)
        tol = max(1.0, 0.005 * mean_load)
        best_r = min(
            elig,
            key=lambda r: (
                0 if (rank_load[r] <= min_l + tol and r in cur_owners[g]) else 1,
                rank_load[r],
                len(rank_experts[r]),
                r,
            ),
        )
        rank_experts[best_r].append(g)
        rank_load[best_r] += share

    new_skew = max(rank_load) / mean_load if mean_load > 0.0 else 1.0

    # Step C: Sticky within-rank slot assignment (minimize local copies)
    new_slot_of: list[list[int]] = [[-1] * e_phys for _ in range(ep_size)]
    rep_phys_ids: list[list[int]] = [[] for _ in range(G)]
    for r in range(ep_size):
        target_set = set(rank_experts[r])
        placed: set[int] = set()
        for s in range(e_phys):
            g_old = cur_slot_of[r][s]
            if g_old in target_set and g_old not in placed:
                new_slot_of[r][s] = g_old
                placed.add(g_old)
        remaining = sorted(target_set - placed)
        rem_idx = 0
        for s in range(e_phys):
            if new_slot_of[r][s] < 0:
                new_slot_of[r][s] = remaining[rem_idx]
                rem_idx += 1
        for s, g in enumerate(new_slot_of[r]):
            rep_phys_ids[g].append(r * e_phys + s)

    return new_slot_of, rep_phys_ids, cur_skew, new_skew


def uelb_remap_reference(
    topk_ids: torch.Tensor,
    rep_table: torch.Tensor,
    rep_count: torch.Tensor,
    ep_size: int,
    e_phys: int,
    *,
    valid_rows: int | None = None,
) -> torch.Tensor:
    """Exact deterministic CPU/reference implementation of UE-LB unique-expert remap."""
    M, topk = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    if M == 0:
        return topk_ids.clone()
    if valid_rows is None:
        valid_rows = M
    G = int(rep_count.shape[0])
    ids_cpu = topk_ids.detach().cpu().tolist()
    tbl_cpu = rep_table.detach().cpu().tolist()
    cnt_cpu = rep_count.detach().cpu().tolist()

    seen: set[int] = set()
    for r in range(min(M, valid_rows)):
        for g in ids_cpu[r]:
            if 0 <= g < G:
                seen.add(int(g))

    chosen_phy: dict[int, int] = {}
    rank_act = [0] * ep_size
    multi_seen: list[int] = []
    for g in sorted(seen):
        c = max(0, min(int(cnt_cpu[g]), len(tbl_cpu[g])))
        if c <= 1:
            phy = int(tbl_cpu[g][0]) if c == 1 else -1
            chosen_phy[g] = phy
            if phy >= 0:
                rank_act[phy // e_phys] += 1
        else:
            multi_seen.append(g)

    for g in multi_seen:
        c = min(int(cnt_cpu[g]), len(tbl_cpu[g]))
        best_phy = -1
        best_r = -1
        best_load = 1 << 30
        for s in range(c):
            phy = int(tbl_cpu[g][s])
            if phy < 0:
                continue
            r = phy // e_phys
            ld = rank_act[r]
            if ld < best_load or (ld == best_load and (best_phy < 0 or phy < best_phy)):
                best_load = ld
                best_phy = phy
                best_r = r
        chosen_phy[g] = best_phy
        if best_r >= 0:
            rank_act[best_r] += 1

    out = []
    for r in range(M):
        if r >= valid_rows:
            out.append([-1] * topk)
        else:
            out.append([chosen_phy.get(int(g), -1) if 0 <= int(g) < G else -1 for g in ids_cpu[r]])
    return torch.tensor(out, dtype=topk_ids.dtype, device=topk_ids.device)


def hash_remap_reference(
    topk_ids: torch.Tensor,
    rep_table: torch.Tensor,
    rep_count: torch.Tensor,
    *,
    tok_offset: int = 0,
    valid_rows: int | None = None,
) -> torch.Tensor:
    """Exact deterministic vectorized hash-remap reference."""
    M, topk = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    if M == 0:
        return topk_ids.clone()
    if valid_rows is None:
        valid_rows = M
    G = int(rep_count.shape[0])
    max_rep = int(rep_table.shape[1])
    device = topk_ids.device
    valid_mask = (topk_ids >= 0) & (topk_ids < G)
    if valid_rows < M:
        row_mask = torch.arange(M, device=device).unsqueeze(1) < valid_rows
        valid_mask = valid_mask & row_mask
    g_safe = torch.where(valid_mask, topk_ids.long(), torch.zeros_like(topk_ids, dtype=torch.long))
    c = rep_count[g_safe].clamp(min=1).long()
    t = (torch.arange(M, device=device, dtype=torch.int64) + int(tok_offset)).unsqueeze(1)
    ridx = ((t + (t >> 5) + g_safe) % c).clamp(min=0, max=max_rep - 1)
    phys = rep_table[g_safe, ridx].to(topk_ids.dtype)
    return torch.where(valid_mask, phys, torch.full_like(topk_ids, -1))


class Dsv41EplbLayerState:
    """Per-layer runtime state for Online EPLB + Hot-Expert Replication + Decode UE-LB."""

    def __init__(
        self,
        *,
        layer_id: int,
        moe: DeepseekV41MoE,
        ep_size: int,
        ep_rank: int,
        global_num_experts: int,
        e_base: int,
        e_phys: int,
        cur_slot_of: list[list[int]],
        hist_gpu: torch.Tensor,
        device: torch.device,
        decode_mode: str = "auto",
        hash_min_m: int = 129,
        uelb_min_m: int = 1,
        uelb_max_m: int = 408,
    ) -> None:
        self.layer_id = layer_id
        self.moe = moe
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.G = global_num_experts
        self.e_base = e_base
        self.e_phys = e_phys
        self.R = e_phys - e_base
        self.max_rep = ep_size
        self.max_multi = min(self.G, max(0, ep_size * self.R))
        self.cur_slot_of = [list(row) for row in cur_slot_of]
        self.hist_gpu = hist_gpu  # view [G] int32 into manager.hist_all[layer_id]
        self.device = device
        self.decode_mode = decode_mode
        self.hash_min_m = max(1, int(hash_min_m))
        self.uelb_min_m = max(1, int(uelb_min_m))
        self.uelb_max_m = max(0, int(uelb_max_m))
        self.has_rebalanced = False

        # Fixed-address GPU lookup tables (100% MUSA-Graph safe; mutated ONLY in-place!)
        self.rep_table = torch.zeros((self.G, self.max_rep), dtype=torch.int32, device=device)
        self.rep_count = torch.ones((self.G,), dtype=torch.int32, device=device)
        self.primary_phy = torch.zeros((self.G,), dtype=torch.int32, device=device)
        self.primary_rank = torch.zeros((self.G,), dtype=torch.int32, device=device)
        self.multi_experts = torch.full((max(1, self.max_multi),), -1, dtype=torch.int32, device=device)

        # Fixed-address per-layer scratch buffers for MUSA Graph capture (total < 32 KiB/layer)
        self._uelb_seen = torch.zeros((self.G,), dtype=torch.int32, device=device)
        self._uelb_chosen = torch.zeros((self.G,), dtype=torch.int32, device=device)
        self._decode_out_buf = torch.empty((512 * 8,), dtype=torch.int64, device=device)

        self._sync_tables_from_cur_slots()

    def _sync_tables_from_cur_slots(self, weights: list[float] | None = None) -> None:
        rep_tbl_cpu = torch.full((self.G, self.max_rep), -1, dtype=torch.int32)
        rep_cnt_cpu = torch.zeros((self.G,), dtype=torch.int32)
        for r in range(self.ep_size):
            for s, g in enumerate(self.cur_slot_of[r]):
                if 0 <= g < self.G:
                    c = int(rep_cnt_cpu[g].item())
                    if c < self.max_rep:
                        rep_tbl_cpu[g, c] = r * self.e_phys + s
                        rep_cnt_cpu[g] = c + 1
        # Assign load-balanced primary_phy across ranks so multi-replica experts
        # do not all pile onto rank 0 in primary decode mode.
        primary_phy_cpu = rep_tbl_cpu[:, 0].clone()
        rank_load = [0.0] * self.ep_size
        multi_list: list[int] = []
        for g in range(self.G):
            c = int(rep_cnt_cpu[g].item())
            w = float(weights[g]) if (weights is not None and g < len(weights)) else 1.0
            if c == 1:
                phy = int(rep_tbl_cpu[g, 0].item())
                primary_phy_cpu[g] = phy
                if phy >= 0:
                    rank_load[phy // self.e_phys] += w
            elif c > 1:
                multi_list.append(g)
        if multi_list:
            multi_sorted = sorted(
                multi_list,
                key=lambda g: (-(float(weights[g]) if (weights is not None and g < len(weights)) else 1.0), g),
            )
            for g in multi_sorted:
                c = int(rep_cnt_cpu[g].item())
                w = float(weights[g]) if (weights is not None and g < len(weights)) else 1.0
                best_phy = int(rep_tbl_cpu[g, 0].item())
                best_r = best_phy // self.e_phys if best_phy >= 0 else 0
                best_ld = float("inf")
                for s in range(c):
                    phy = int(rep_tbl_cpu[g, s].item())
                    if phy < 0:
                        continue
                    r = phy // self.e_phys
                    ld = rank_load[r]
                    if ld < best_ld or (ld == best_ld and phy < best_phy):
                        best_ld = ld
                        best_phy = phy
                        best_r = r
                primary_phy_cpu[g] = best_phy
                rank_load[best_r] += w
        primary_rank_cpu = torch.where(
            rep_cnt_cpu == 1,
            primary_phy_cpu // self.e_phys,
            torch.full((self.G,), -1, dtype=torch.int32),
        )
        multi_cpu = torch.full((max(1, self.max_multi),), -1, dtype=torch.int32)
        if multi_list:
            lim = min(len(multi_list), multi_cpu.numel())
            multi_cpu[:lim] = torch.tensor(multi_list[:lim], dtype=torch.int32)

        self.rep_table.copy_(rep_tbl_cpu.to(self.device))
        self.rep_count.copy_(rep_cnt_cpu.to(self.device))
        self.primary_phy.copy_(primary_phy_cpu.to(self.device))
        self.primary_rank.copy_(primary_rank_cpu.to(self.device))
        self.multi_experts.copy_(multi_cpu.to(self.device))

    def _alloc_remap_out(self, rows: int, topk: int, *, graph_safe: bool) -> torch.Tensor:
        need = rows * topk
        if graph_safe and need <= self._decode_out_buf.numel():
            return self._decode_out_buf[:need].view(rows, topk)
        return torch.empty((rows, topk), dtype=torch.int64, device=self.device)

    def remap_and_count(
        self,
        topk_ids: torch.Tensor,
        *,
        is_decode: bool,
        tok_offset: int = 0,
        valid_rows: int | None = None,
        do_count: bool = True,
    ) -> torch.Tensor:
        """Map logical expert IDs [M, topk] int64 -> physical expert IDs [0, ep_size*e_phys)."""
        M, topk = int(topk_ids.shape[0]), int(topk_ids.shape[1])
        if M == 0:
            return topk_ids
        if valid_rows is None:
            valid_rows = M
        ids_c = topk_ids if (topk_ids.is_contiguous() and topk_ids.dtype == torch.int64) else topk_ids.to(torch.int64).contiguous()
        total_routes = M * topk
        valid_routes = min(M, valid_rows) * topk
        if _is_capture_or_startup(ids_c.device):
            # Inside MUSA Graph capture: still record count only for real graph replays when
            # NOT in startup precapture warmup; never count dummy startup precapture tokens.
            is_cap_only = _is_stream_capturing(ids_c.device)
            count_flag = 1 if (do_count and self.ep_rank == 0 and is_cap_only) else 0
        else:
            count_flag = 1 if (do_count and self.ep_rank == 0) else 0

        use_uelb = (
            is_decode
            and self.decode_mode == "uelb"
            and self.max_multi > 0
            and self.uelb_min_m <= M <= self.uelb_max_m
        )
        use_primary = (
            is_decode
            and (
                self.decode_mode == "primary"
                or (self.decode_mode == "auto" and (self.max_multi == 0 or M < self.hash_min_m))
                or (self.decode_mode == "uelb" and self.max_multi == 0)
                or (self.decode_mode == "uelb" and M < self.uelb_min_m)
            )
        )

        if _HAS_TRITON and ids_c.device.type == "musa":
            out = self._alloc_remap_out(M, topk, graph_safe=is_decode)
            grid = ((total_routes + 255) // 256,)
            if use_uelb:
                _eplb_uelb_mark_kernel[grid](
                    ids_c,
                    self._uelb_seen,
                    self.hist_gpu,
                    total_routes,
                    valid_routes,
                    G=self.G,
                    DO_COUNT=count_flag,
                    BLOCK=256,
                )
                _eplb_uelb_assign_kernel[(1,)](
                    self._uelb_seen,
                    self._uelb_chosen,
                    self.primary_phy,
                    self.primary_rank,
                    self.multi_experts,
                    self.rep_table,
                    self.rep_count,
                    G=self.G,
                    G_PAD=_next_pow2(self.G),
                    EP_SIZE=self.ep_size,
                    E_PHYS=self.e_phys,
                    MAX_REP=self.max_rep,
                    MAX_MULTI=self.max_multi,
                )
                _eplb_uelb_gather_kernel[grid](
                    ids_c,
                    out,
                    self._uelb_chosen,
                    total_routes,
                    valid_routes,
                    G=self.G,
                    BLOCK=256,
                )
                return out
            if use_primary:
                _eplb_primary_remap_and_count_kernel[grid](
                    ids_c,
                    out,
                    self.primary_phy,
                    self.hist_gpu,
                    total_routes,
                    valid_routes,
                    G=self.G,
                    DO_COUNT=count_flag,
                    BLOCK=256,
                )
                return out
            c_stride = 16 if (count_flag and not is_decode and M >= 4096) else 1
            _eplb_hash_remap_and_count_kernel[grid](
                ids_c,
                out,
                self.rep_table,
                self.rep_count,
                self.hist_gpu,
                total_routes,
                valid_routes,
                int(tok_offset),
                TOPK=topk,
                G=self.G,
                MAX_REP=self.max_rep,
                DO_COUNT=count_flag,
                COUNT_STRIDE=c_stride,
                BLOCK=256,
            )
            return out

        # Pure PyTorch reference / CPU fallback
        valid_mask = (ids_c >= 0) & (ids_c < self.G)
        if valid_rows < M:
            row_mask = torch.arange(M, device=ids_c.device).unsqueeze(1) < valid_rows
            valid_mask = valid_mask & row_mask
        if count_flag:
            valid_vals = ids_c[valid_mask]
            if valid_vals.numel() > 0:
                bc = torch.bincount(valid_vals, minlength=self.G)[: self.G].to(torch.int32)
                self.hist_gpu.add_(bc)
        if use_uelb:
            return uelb_remap_reference(
                ids_c, self.rep_table, self.rep_count, self.ep_size, self.e_phys, valid_rows=valid_rows
            )
        if use_primary:
            g_safe = torch.where(valid_mask, ids_c, torch.zeros_like(ids_c))
            phys = self.primary_phy[g_safe].to(torch.int64)
            return torch.where(valid_mask, phys, torch.full_like(ids_c, -1))
        return hash_remap_reference(
            ids_c, self.rep_table, self.rep_count, tok_offset=tok_offset, valid_rows=valid_rows
        )

    def migrate_weights_inplace(
        self,
        new_slot_of: list[list[int]],
        ep_group: dist.ProcessGroup | None,
        *,
        weights: list[float] | None = None,
    ) -> int:
        """Migrate all 6 MXFP4 weight/scale tensors in-place across EP ranks.

        Preserves every GPU tensor `data_ptr()` so all captured MUSA Graphs stay valid.
        Returns the number of remote experts received by this rank.
        """
        ep_size = self.ep_size
        my_rank = self.ep_rank
        e_phys = self.e_phys

        cur_locs: dict[int, list[tuple[int, int]]] = {}
        for r in range(ep_size):
            for s, g in enumerate(self.cur_slot_of[r]):
                if 0 <= g < self.G:
                    cur_locs.setdefault(g, []).append((r, s))

        send_slots_by_dst: list[list[int]] = [[] for _ in range(ep_size)]
        recv_dst_slots_by_src: list[list[int]] = [[] for _ in range(ep_size)]
        local_moves: list[tuple[int, int]] = []
        any_remote = False

        for dst_r in range(ep_size):
            dst_cur: dict[int, int] = {}
            for s, g in enumerate(self.cur_slot_of[dst_r]):
                if 0 <= g < self.G and g not in dst_cur:
                    dst_cur[g] = s
            for dst_s in range(e_phys):
                g = new_slot_of[dst_r][dst_s]
                if g < 0:
                    continue
                if g in dst_cur:
                    src_s = dst_cur[g]
                    if dst_r == my_rank and src_s != dst_s:
                        local_moves.append((src_s, dst_s))
                else:
                    any_remote = True
                    srcs = cur_locs[g]
                    src_r, src_s = srcs[dst_r % len(srcs)]
                    if src_r == my_rank:
                        send_slots_by_dst[dst_r].append(src_s)
                    if dst_r == my_rank:
                        recv_dst_slots_by_src[src_r].append(dst_s)

        send_splits = [len(lst) for lst in send_slots_by_dst]
        recv_splits = [len(lst) for lst in recv_dst_slots_by_src]
        flat_send_slots = [s for lst in send_slots_by_dst for s in lst]
        flat_recv_dst_slots = [s for lst in recv_dst_slots_by_src for s in lst]
        total_send = len(flat_send_slots)
        total_recv = len(flat_recv_dst_slots)

        if not any_remote and not local_moves:
            self.cur_slot_of = [list(row) for row in new_slot_of]
            self._sync_tables_from_cur_slots(weights=weights)
            return 0

        if any_remote and ep_group is None:
            raise RuntimeError("EPLB remote weight migration requires an active EP process group")

        send_idx = (
            torch.tensor(flat_send_slots, dtype=torch.long, device=self.device)
            if total_send > 0
            else None
        )
        recv_dst_idx = (
            torch.tensor(flat_recv_dst_slots, dtype=torch.long, device=self.device)
            if total_recv > 0
            else None
        )
        loc_src_idx = (
            torch.tensor([p[0] for p in local_moves], dtype=torch.long, device=self.device)
            if local_moves
            else None
        )
        loc_dst_idx = (
            torch.tensor([p[1] for p in local_moves], dtype=torch.long, device=self.device)
            if local_moves
            else None
        )

        assert self.moe.expert_gate_up_res is not None and self.moe.expert_gate_up_epi is not None
        assert self.moe.expert_down_res is not None and self.moe.expert_down_epi is not None
        tensors = (
            self.moe.expert_gate_up.data,
            self.moe.expert_gate_up_res,
            self.moe.expert_gate_up_epi,
            self.moe.expert_down.data,
            self.moe.expert_down_res,
            self.moe.expert_down_epi,
        )
        for T in tensors:
            # MCCL all_to_all_single is safest on uint8/float32; view int8 as uint8 zero-copy.
            t_view = T.view(torch.uint8) if T.dtype == torch.int8 else T
            tail_shape = t_view.shape[1:]
            loc_tmp = t_view.index_select(0, loc_src_idx) if loc_src_idx is not None else None
            send_buf = None
            recv_buf = None
            if any_remote:
                if send_idx is not None:
                    send_buf = t_view.index_select(0, send_idx).contiguous()
                else:
                    send_buf = torch.empty((0, *tail_shape), dtype=t_view.dtype, device=self.device)
                recv_buf = torch.empty((total_recv, *tail_shape), dtype=t_view.dtype, device=self.device)
                dist.all_to_all_single(
                    recv_buf,
                    send_buf,
                    output_split_sizes=recv_splits,
                    input_split_sizes=send_splits,
                    group=ep_group,
                )
            if loc_tmp is not None and loc_dst_idx is not None:
                t_view.index_copy_(0, loc_dst_idx, loc_tmp)
            if recv_dst_idx is not None and total_recv > 0 and recv_buf is not None:
                t_view.index_copy_(0, recv_dst_idx, recv_buf)
            del send_buf, recv_buf, loc_tmp

        self.cur_slot_of = [list(row) for row in new_slot_of]
        self._sync_tables_from_cur_slots(weights=weights)
        self.has_rebalanced = True
        return total_recv


class Dsv41EplbManager:
    """Process-wide Online Dynamic EPLB controller across registered target layers."""

    def __init__(self) -> None:
        self.layers: dict[int, Dsv41EplbLayerState] = {}
        self.max_layers = 64
        self.G = 384
        self.hist_all: torch.Tensor | None = None
        self.ema_counts: dict[int, list[float]] = {}
        self.prefill_steps_seen = 0
        self.rebalances_done = 0
        self.decode_tokens_accum = 0
        self.decode_rebalances = 0
        self.init_json_applied = False
        self.device: torch.device | None = None

        self.warmup_steps = _parse_int_env("XLLM_DSV41_EPLB_WARMUP_STEPS", 1)
        self.warmup2_steps = _parse_int_env("XLLM_DSV41_EPLB_WARMUP2_STEPS", 4)
        self.interval = _parse_int_env("XLLM_DSV41_EPLB_INTERVAL", 256)
        self.min_tokens = _parse_int_env("XLLM_DSV41_EPLB_MIN_TOKENS", 1024)
        self.skew_thresh = _parse_float_env("XLLM_DSV41_EPLB_SKEW_THRESH", 1.12)
        self.min_gain_ratio = _parse_float_env("XLLM_DSV41_EPLB_MIN_GAIN_RATIO", 0.95)
        self.ema_alpha = _parse_float_env("XLLM_DSV41_EPLB_EMA_ALPHA", 0.50)
        self.decode_warmup_tokens = _parse_int_env("XLLM_DSV41_EPLB_DECODE_WARMUP_TOKENS", 1024)
        self.decode_interval_tokens = _parse_int_env("XLLM_DSV41_EPLB_DECODE_INTERVAL_TOKENS", 500000)
        self.log_enabled = parse_bool_env("XLLM_DSV41_EPLB_LOG", True)

        # Optional standalone skew/timing profiler (active ONLY when XLLM_DSV41_EPLB_PROFILE_DIR is set)
        self.profile_dir = eplb_profile_dir()
        self._prof_hist_prefill: dict[int, list[int]] = {}
        self._prof_hist_decode: dict[int, list[int]] = {}
        self._prof_prefill_ms: dict[int, list[tuple[float, float, int]]] = {}
        self._prof_decode_stats: dict[int, list[tuple[int, int, int]]] = {}
        self._prof_steps_logged = 0

    def ensure_hist(self, device: torch.device, G: int) -> torch.Tensor:
        if self.hist_all is None or self.hist_all.device != device or self.hist_all.size(1) != G:
            self.G = G
            self.device = device
            self.hist_all = torch.zeros((self.max_layers, G), dtype=torch.int32, device=device)
        return self.hist_all

    def register_layer(self, state: Dsv41EplbLayerState) -> None:
        self.layers[state.layer_id] = state

    def maybe_apply_init_json(self, device: torch.device) -> None:
        """Warm-start placement from a JSON profile ({"layers": {"0": [...384...]}})."""
        if self.init_json_applied or not self.layers:
            return
        init_path = os.getenv("XLLM_DSV41_EPLB_INIT_JSON", "").strip()
        if not init_path:
            self.init_json_applied = True
            return
        # Wait until all expected layers are registered before warm-starting once.
        if not os.path.isfile(init_path):
            self.init_json_applied = True
            logger.warning(f"V41_EPLB_INIT_JSON_MISSING path={init_path}")
            return
        self.init_json_applied = True
        try:
            with open(init_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            layers_map = data.get("layers", data)
            ep_group = _get_ep_process_group(device)
            t0 = time.perf_counter()
            migrated = 0
            max_sk_before = 1.0
            max_sk_after = 1.0
            for lid, st in sorted(self.layers.items()):
                cnts = layers_map.get(str(lid))
                if not cnts or len(cnts) != st.G:
                    continue
                cnts_f = [float(x) for x in cnts]
                new_slot_of, _, cur_sk, new_sk = compute_balanced_placement(
                    cnts_f, st.cur_slot_of, st.ep_size, st.e_phys
                )
                max_sk_before = max(max_sk_before, cur_sk)
                if cur_sk > self.skew_thresh and new_sk < cur_sk * self.min_gain_ratio:
                    st.migrate_weights_inplace(new_slot_of, ep_group, weights=cnts_f)
                    self.ema_counts[lid] = cnts_f
                    migrated += 1
                    max_sk_after = max(max_sk_after, new_sk)
                else:
                    max_sk_after = max(max_sk_after, cur_sk)
            if device.type == "musa":
                torch.musa.synchronize(device)
            if ep_group is not None:
                dist.barrier(group=ep_group)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            first_st = next(iter(self.layers.values()))
            if self.log_enabled and first_st.ep_rank == 0:
                logger.info(
                    f"V41_EPLB_WARMSTART migrated={migrated}/{len(self.layers)} "
                    f"max_skew={max_sk_before:.2f}x->{max_sk_after:.2f}x "
                    f"ms={dt_ms:.1f} path={init_path}"
                )
        except Exception as ex:
            logger.warning(f"V41_EPLB_WARMSTART_FAILED path={init_path} err={ex}")

    def on_layer_complete(
        self,
        layer_id: int,
        rows: int,
        *,
        is_prefill_wide: bool,
        device: torch.device,
    ) -> None:
        """Check and execute online rebalancing at step boundaries outside graph capture."""
        if not self.layers or self.hist_all is None:
            return
        if _is_capture_or_startup(device):
            # Clear any residual histograms accumulated during startup dummy profiling/precapture.
            if not _is_stream_capturing(device):
                self.hist_all.zero_()
                self.decode_tokens_accum = 0
            return
        max_reg_lid = max(self.layers)
        # Under bounded SWA replay, L0..19 run wide prefill while L20..39 run <=128 rows.
        # Trigger L0..19 rebalance cleanly right after the last source layer (L19 or max_reg_lid)
        # finishes a wide prefill, and trigger L20..39 / decode rebalance at max_reg_lid.
        src_trigger = min(19, max_reg_lid)
        if is_prefill_wide and layer_id == src_trigger and rows >= self.min_tokens:
            next_step = self.prefill_steps_seen + 1
            should_check = (
                next_step == self.warmup_steps
                or (
                    self.warmup2_steps > self.warmup_steps
                    and next_step == self.warmup2_steps
                )
                or (
                    next_step > max(self.warmup_steps, self.warmup2_steps)
                    and self.interval > 0
                    and (
                        (next_step - max(self.warmup_steps, self.warmup2_steps))
                        % self.interval
                        == 0
                    )
                )
            )
            if should_check:
                target_lids = [lid for lid in sorted(self.layers) if lid <= src_trigger]
                accepted = self._rebalance_layers(target_lids, rows, device, reason="prefill")
                if accepted:
                    self.prefill_steps_seen = next_step
            else:
                self.prefill_steps_seen = next_step
            return

        # Under bounded SWA replay, L20..L(max-1) run ~128 rows on prefill while the final
        # logit-only layer L(max) sees only 1 row. Accumulate SWA/decode rows from L(max-1)
        # (when present) plus L(max) when rows > 1, then trigger rebalance cleanly at L(max).
        if not is_prefill_wide and rows > 0 and self.decode_warmup_tokens > 0:
            if max_reg_lid > src_trigger and layer_id == max_reg_lid - 1:
                self.decode_tokens_accum += int(rows)
                return
            if layer_id == max_reg_lid:
                if max_reg_lid <= src_trigger or rows > 1:
                    self.decode_tokens_accum += int(rows)
                thresh = (
                    self.decode_warmup_tokens
                    if self.decode_rebalances == 0
                    else self.decode_interval_tokens
                )
                if thresh > 0 and self.decode_tokens_accum >= thresh:
                    self.decode_tokens_accum = 0
                    replay_lids = [lid for lid in sorted(self.layers) if lid > src_trigger]
                    if self.prefill_steps_seen > 0:
                        if not replay_lids:
                            return
                        target_lids = replay_lids
                    else:
                        target_lids = sorted(self.layers)
                    if self._rebalance_layers(target_lids, rows, device, reason="decode"):
                        self.decode_rebalances += 1

    def _rebalance_layers(
        self,
        target_lids: list[int],
        rows: int,
        device: torch.device,
        *,
        reason: str,
    ) -> bool:
        if not target_lids or self.hist_all is None:
            return False
        ep_group = _get_ep_process_group(device)
        t0 = time.perf_counter()

        # Drain all GPU streams before reading histograms & mutating weights in-place.
        if device.type == "musa":
            torch.musa.synchronize(device)
        # Only rank 0 accumulates counts; broadcast guarantees 100% bit-identical decisions across EP8.
        if ep_group is not None:
            dist.broadcast(self.hist_all, src=0, group=ep_group)
        hist_cpu = self.hist_all.cpu().tolist()
        for lid in target_lids:
            self.hist_all[lid].zero_()

        # Guard against dummy all-zero / constant-token memory-profiling steps (which hit <=16 experts out of 384).
        min_active = min(32, max(1, self.G // 12))
        max_active_seen = max(
            (sum(1 for x in hist_cpu[lid] if x > 0) for lid in target_lids),
            default=0,
        )
        if max_active_seen < min_active:
            first_st = self.layers[target_lids[0]]
            if self.log_enabled and first_st.ep_rank == 0:
                logger.info(
                    f"V41_EPLB_SKIP_DEGENERATE reason={reason} rows={rows} "
                    f"max_active_experts={max_active_seen} < {min_active}"
                )
            return False

        migrated = 0
        total_recv_exp = 0
        skew_before_max = 1.0
        skew_after_max = 1.0
        l14_info = ""

        for lid in target_lids:
            st = self.layers.get(lid)
            if st is None:
                continue
            raw = [float(x) for x in hist_cpu[lid]]
            if sum(raw) <= 0.0:
                continue
            prev = self.ema_counts.get(lid)
            if prev is None or self.rebalances_done == 0:
                eff = raw
            else:
                a = self.ema_alpha
                eff = [a * r + (1.0 - a) * p for r, p in zip(raw, prev)]
            self.ema_counts[lid] = eff

            new_slot_of, rep_phys, cur_sk, new_sk = compute_balanced_placement(
                eff, st.cur_slot_of, st.ep_size, st.e_phys
            )
            if cur_sk > skew_before_max:
                skew_before_max = cur_sk

            if cur_sk > self.skew_thresh and new_sk < cur_sk * self.min_gain_ratio:
                n_recv = st.migrate_weights_inplace(new_slot_of, ep_group, weights=eff)
                migrated += 1
                total_recv_exp += n_recv
                eff_after = new_sk
            else:
                eff_after = cur_sk

            if eff_after > skew_after_max:
                skew_after_max = eff_after
            if lid == 14:
                max_c = max((len(x) for x in rep_phys), default=1)
                l14_info = f" L14={cur_sk:.2f}x->{eff_after:.2f}x(maxRep={max_c})"

        if migrated > 0:
            self.rebalances_done += 1
            if device.type == "musa":
                torch.musa.synchronize(device)
            if ep_group is not None:
                dist.barrier(group=ep_group)
            # CRITICAL: NEVER call torch.musa.empty_cache() after graph capture (causes MUSA IMA!).

        dt_ms = (time.perf_counter() - t0) * 1000.0
        first_st = self.layers[target_lids[0]]
        if self.log_enabled and first_st.ep_rank == 0:
            logger.info(
                f"V41_EPLB_REBALANCE reason={reason} step={self.prefill_steps_seen} rows={rows} "
                f"migrated={migrated}/{len(target_lids)} recv_exp={total_recv_exp} "
                f"max_skew={skew_before_max:.2f}x->{skew_after_max:.2f}x{l14_info} ms={dt_ms:.1f}"
            )
        return True

    def record_profile_step(
        self,
        *,
        layer_id: int,
        ep_rank: int,
        ep_size: int,
        e_phys: int,
        G: int,
        expert_ids: torch.Tensor,
        is_prefill: bool,
        moe_ms: float = 0.0,
        rs_ms: float = 0.0,
    ) -> None:
        """Diagnostic-only skew & timing recorder (zero cost unless XLLM_DSV41_EPLB_PROFILE_DIR is set)."""
        if not self.profile_dir or G != 384 or _is_capture_or_startup(expert_ids.device):
            return
        ids_flat = expert_ids.detach().reshape(-1)
        valid = (ids_flat >= 0) & (ids_flat < G)
        bc = torch.bincount(ids_flat[valid].long(), minlength=G)[:G].cpu().tolist()
        target = self._prof_hist_prefill if is_prefill else self._prof_hist_decode
        acc = target.get(layer_id)
        if acc is None:
            target[layer_id] = [int(x) for x in bc]
        else:
            for i in range(G):
                acc[i] += int(bc[i])
        if is_prefill:
            self._prof_prefill_ms.setdefault(layer_id, []).append((moe_ms, rs_ms, int(expert_ids.size(0))))
        else:
            # Per-step active experts on each rank for decode
            unique_g = torch.unique(ids_flat[valid]).cpu().tolist()
            per_r = [0] * ep_size
            for g in unique_g:
                r = int(g) // e_phys
                if 0 <= r < ep_size:
                    per_r[r] += 1
            self._prof_decode_stats.setdefault(layer_id, []).append(
                (int(expert_ids.size(0)), max(per_r), sum(per_r))
            )
        if layer_id in (19, 39):
            self._prof_steps_logged += 1
            if self._prof_steps_logged % 4 == 0:
                self._flush_profile(ep_rank)

    def _flush_profile(self, ep_rank: int) -> None:
        if not self.profile_dir:
            return
        try:
            os.makedirs(self.profile_dir, exist_ok=True)
            out_path = os.path.join(self.profile_dir, f"eplb_profile_rank{ep_rank}.json")
            payload = {
                "rank": ep_rank,
                "prefill_hist": {str(k): v for k, v in sorted(self._prof_hist_prefill.items())},
                "decode_hist": {str(k): v for k, v in sorted(self._prof_hist_decode.items())},
                "prefill_ms": {str(k): v[-16:] for k, v in sorted(self._prof_prefill_ms.items())},
                "decode_active": {str(k): v[-32:] for k, v in sorted(self._prof_decode_stats.items())},
            }
            tmp_path = out_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp_path, out_path)
        except Exception:
            pass


_GLOBAL_MANAGER: Dsv41EplbManager | None = None


def get_eplb_manager() -> Dsv41EplbManager:
    global _GLOBAL_MANAGER
    if _GLOBAL_MANAGER is None:
        _GLOBAL_MANAGER = Dsv41EplbManager()
    return _GLOBAL_MANAGER


def reset_eplb_manager_for_test() -> Dsv41EplbManager:
    global _GLOBAL_MANAGER
    _GLOBAL_MANAGER = Dsv41EplbManager()
    return _GLOBAL_MANAGER


def _expand_fp4_tensor(t: torch.Tensor, e_phys: int, fill_val: int | float) -> torch.Tensor:
    e_base = int(t.shape[0])
    out = torch.empty((e_phys, *t.shape[1:]), dtype=t.dtype, device=t.device)
    out[:e_base].copy_(t)
    if e_phys > e_base:
        out[e_base:].fill_(fill_val)
    return out


def eplb_prealloc_extra_slots(
    *,
    ep_size: int,
    n_routed_experts: int,
    experts_per_rank: int,
    layer_id: int,
    device: torch.device,
) -> int:
    """Return extra MXFP4 expert slots R to pre-allocate in __init__ (zero CachingAllocator fragmentation)."""
    if not eplb_enabled() or device.type != "musa":
        return 0
    max_layer = _parse_int_env("XLLM_DSV41_EPLB_MAX_LAYER", 20)
    if ep_size != 8 or n_routed_experts != 384 or experts_per_rank != 48 or layer_id < 0 or layer_id >= max_layer:
        return 0
    R = _parse_int_env("XLLM_DSV41_EPLB_REPLICAS", 2)
    replay_r = _parse_int_env("XLLM_DSV41_EPLB_REPLAY_REPLICAS", -1)
    if layer_id >= 20 and replay_r >= 0:
        R = replay_r
    max_r = max(0, 64 - experts_per_rank)
    return max(0, min(R, max_r))


def register_eplb_layer_after_loading(
    moe: DeepseekV41MoE,
    *,
    allow_cpu: bool = False,
    replicas_override: int | None = None,
    decode_mode_override: str | None = None,
) -> Dsv41EplbLayerState | None:
    """Register native MXFP4 target layer with Dsv41EplbManager (expanding tensors if not pre-allocated).

    Called at the very end of `DeepseekV41MoE.load_weights` (strictly for native MXFP4
    target layers, BEFORE KV cache profiling and MUSA Graph capture).
    """
    if not allow_cpu and not eplb_enabled():
        return None
    if not getattr(moe, "_is_native_fp4", False):
        return None
    if not allow_cpu and moe.device.type != "musa":
        return None

    ep_size = int(moe.cfg.ep_size)
    ep_rank = int(moe.cfg.ep_rank)
    G = int(moe.cfg.n_routed_experts)
    e_base = int(moe.experts_per_rank)
    layer_id = int(moe.layer_id)
    max_layer = _parse_int_env("XLLM_DSV41_EPLB_MAX_LAYER", 20)

    # Guard production activation strictly to 384-expert EP8 target layers (never touch DSpark draft 128/16).
    if not allow_cpu:
        if ep_size != 8 or G != 384 or e_base != 48 or layer_id < 0 or layer_id >= max_layer:
            return None
        if _get_ep_process_group(moe.device) is None:
            return None
    else:
        if ep_size <= 0 or e_base <= 0 or G != ep_size * e_base:
            return None

    if replicas_override is not None:
        R = int(replicas_override)
    else:
        R = _parse_int_env("XLLM_DSV41_EPLB_REPLICAS", 2)
        replay_r = _parse_int_env("XLLM_DSV41_EPLB_REPLAY_REPLICAS", -1)
        if layer_id >= 20 and replay_r >= 0:
            R = replay_r
    # Keep E_phys <= 64 on EP8 target so ALL MP31 SMEM fast paths (<= 64 experts) remain active!
    max_r = max(0, 64 - e_base) if not allow_cpu else 16
    R = max(0, min(R, max_r))
    e_phys = e_base + R

    # After DeepseekV41MoE.load_weights() (both strided and contiguous), logical gate row
    # g = r * e_base + s ALWAYS resides at rank r, local slot s for 0 <= s < e_base.
    cur_slot_of: list[list[int]] = [[-1] * e_phys for _ in range(ep_size)]
    for r in range(ep_size):
        for s in range(e_base):
            cur_slot_of[r][s] = r * e_base + s

    # Fast path: tensors were already pre-allocated at e_phys in __init__ / load_weights (zero fragmentation).
    need_expand = int(moe.expert_gate_up.shape[0]) != e_phys
    if need_expand:
        assert moe.expert_gate_up_res is not None and moe.expert_gate_up_epi is not None
        assert moe.expert_down_res is not None and moe.expert_down_epi is not None

        new_gu = _expand_fp4_tensor(moe.expert_gate_up.data[:e_base], e_phys, 0)
        moe.register_parameter("expert_gate_up", nn.Parameter(new_gu, requires_grad=False))
        del new_gu

        new_gu_res = _expand_fp4_tensor(moe.expert_gate_up_res[:e_base], e_phys, 127)
        moe.expert_gate_up_res = new_gu_res
        del new_gu_res

        new_gu_epi = _expand_fp4_tensor(moe.expert_gate_up_epi[:e_base], e_phys, 0.0)
        moe.expert_gate_up_epi = new_gu_epi
        del new_gu_epi

        new_dn = _expand_fp4_tensor(moe.expert_down.data[:e_base], e_phys, 0)
        moe.register_parameter("expert_down", nn.Parameter(new_dn, requires_grad=False))
        del new_dn

        new_dn_res = _expand_fp4_tensor(moe.expert_down_res[:e_base], e_phys, 127)
        moe.expert_down_res = new_dn_res
        del new_dn_res

        new_dn_epi = _expand_fp4_tensor(moe.expert_down_epi[:e_base], e_phys, 0.0)
        moe.expert_down_epi = new_dn_epi
        del new_dn_epi

        if moe.device.type == "musa" and hasattr(torch.musa, "empty_cache"):
            torch.musa.empty_cache()

    moe.experts_per_rank = e_phys
    moe.first_expert = ep_rank * e_phys

    decode_mode = (
        decode_mode_override
        if decode_mode_override is not None
        else os.getenv("XLLM_DSV41_EPLB_DECODE_MODE", "auto").strip().lower()
    )
    if decode_mode not in ("auto", "uelb", "hash", "primary"):
        logger.warning(f"Ignoring invalid XLLM_DSV41_EPLB_DECODE_MODE={decode_mode!r}; using 'auto'")
        decode_mode = "auto"
    hash_min_m = _parse_int_env("XLLM_DSV41_EPLB_HASH_MIN_M", 129)
    uelb_min_m = _parse_int_env("XLLM_DSV41_EPLB_UELB_MIN_M", 1)
    uelb_max_m = _parse_int_env("XLLM_DSV41_EPLB_UELB_MAX_M", 408)

    manager = get_eplb_manager()
    hist_all = manager.ensure_hist(moe.device, G)
    state = Dsv41EplbLayerState(
        layer_id=layer_id,
        moe=moe,
        ep_size=ep_size,
        ep_rank=ep_rank,
        global_num_experts=G,
        e_base=e_base,
        e_phys=e_phys,
        cur_slot_of=cur_slot_of,
        hist_gpu=hist_all[layer_id],
        device=moe.device,
        decode_mode=decode_mode,
        hash_min_m=hash_min_m,
        uelb_min_m=uelb_min_m,
        uelb_max_m=uelb_max_m,
    )
    manager.register_layer(state)
    moe._eplb_state = state

    if moe.device.type == "musa":
        _warmup_eplb_triton_kernels(
            moe.device,
            G=G,
            topk=int(moe.experts_per_token),
            ep_size=ep_size,
            e_phys=e_phys,
            max_rep=ep_size,
            max_multi=state.max_multi,
        )

    # Once the final eligible target layer finishes loading, apply optional INIT_JSON warm-start
    # right away (BEFORE KV cache sizing & BEFORE Q6 MUSA Graph capture!).
    expected_last = min(int(moe.cfg.n_layers) - 1, max_layer - 1)
    if layer_id == expected_last and not allow_cpu:
        manager.maybe_apply_init_json(moe.device)

    if layer_id == 0 and ep_rank == 0:
        logger.info(
            f"V41_EPLB_ENABLED E_base={e_base}->E_phys={e_phys} R={R} max_layer={max_layer} "
            f"decode_mode={decode_mode} hash_min_m={hash_min_m} uelb_m=[{uelb_min_m},{uelb_max_m}] "
            f"warmup={manager.warmup_steps}/{manager.warmup2_steps} interval={manager.interval} "
            f"skew_thresh={manager.skew_thresh:.2f}"
        )
    return state


__all__ = [
    "Dsv41EplbLayerState",
    "Dsv41EplbManager",
    "compute_balanced_placement",
    "eplb_enabled",
    "eplb_prealloc_extra_slots",
    "eplb_profile_dir",
    "get_eplb_manager",
    "hash_remap_reference",
    "register_eplb_layer_after_loading",
    "reset_eplb_manager_for_test",
    "uelb_remap_reference",
]
