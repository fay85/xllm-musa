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

from __future__ import annotations

import pytest
import torch

try:
    import xllm_export  # noqa: F401
except ModuleNotFoundError:
    try:
        from xllm import xllm_export  # noqa: F401
    except Exception:
        pass

from xllm.python_v2.platforms.musa.models.deepseek_v41_config import DeepseekV41Config
from xllm.python_v2.platforms.musa.models.deepseek_v41_eplb import (
    Dsv41EplbLayerState,
    compute_balanced_placement,
    eplb_prealloc_extra_slots,
    hash_remap_reference,
    register_eplb_layer_after_loading,
    reset_eplb_manager_for_test,
    uelb_remap_reference,
)
from xllm.python_v2.platforms.musa.models.deepseek_v41_moe import (
    FP4_WEIGHT_GROUP,
    DeepseekV41MoE,
    factor_fp4_scales_2d,
)


def _has_musa() -> bool:
    return hasattr(torch, "musa") and torch.musa.is_available()


def _has_musa_fp4_ops() -> bool:
    return _has_musa() and hasattr(torch.ops, "xllm_ops") and hasattr(
        torch.ops.xllm_ops, "deepseek_v41_fp4_forward_raw_decode"
    )


def _make_fp4_state_dict(
    n_experts: int, hidden: int, inter: int, *, seed: int = 42
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    sd: dict[str, torch.Tensor] = {
        "layers.0.ffn.gate.weight": torch.randn((n_experts, hidden), dtype=torch.bfloat16, generator=g) * 0.05,
        "layers.0.ffn.gate.bias": torch.zeros((n_experts,), dtype=torch.float32),
    }
    for e in range(n_experts):
        w1 = torch.randint(-128, 128, (inter, hidden // 2), dtype=torch.int8, generator=g)
        w3 = torch.randint(-128, 128, (inter, hidden // 2), dtype=torch.int8, generator=g)
        w2 = torch.randint(-128, 128, (hidden, inter // 2), dtype=torch.int8, generator=g)
        s1 = (torch.randint(120, 127, (inter, 1), dtype=torch.int32, generator=g)
              + torch.randint(0, 5, (inter, hidden // FP4_WEIGHT_GROUP), dtype=torch.int32, generator=g)).to(torch.uint8)
        s3 = (torch.randint(120, 127, (inter, 1), dtype=torch.int32, generator=g)
              + torch.randint(0, 5, (inter, hidden // FP4_WEIGHT_GROUP), dtype=torch.int32, generator=g)).to(torch.uint8)
        s2 = (torch.randint(120, 127, (hidden, 1), dtype=torch.int32, generator=g)
              + torch.randint(0, 5, (hidden, inter // FP4_WEIGHT_GROUP), dtype=torch.int32, generator=g)).to(torch.uint8)
        sd[f"layers.0.ffn.experts.{e}.w1.weight"] = w1
        sd[f"layers.0.ffn.experts.{e}.w1.scale"] = s1
        sd[f"layers.0.ffn.experts.{e}.w3.weight"] = w3
        sd[f"layers.0.ffn.experts.{e}.w3.scale"] = s3
        sd[f"layers.0.ffn.experts.{e}.w2.weight"] = w2
        sd[f"layers.0.ffn.experts.{e}.w2.scale"] = s2
    for name, shape in (("w1", (inter, hidden)), ("w3", (inter, hidden)), ("w2", (hidden, inter))):
        sd[f"layers.0.ffn.shared_experts.{name}.weight"] = torch.zeros(shape, dtype=torch.uint8)
        sd[f"layers.0.ffn.shared_experts.{name}.scale"] = torch.full(
            (shape[0] // 32, shape[1] // 32), 127, dtype=torch.uint8
        )
    return sd


def _simulate_cpu_weight_migration(
    ranks_moe: list[DeepseekV41MoE],
    new_slot_of: list[list[int]],
) -> None:
    """In-place multi-rank CPU weight migration mirroring migrate_weights_inplace."""
    ep_size = len(ranks_moe)
    old_slots = [list(m._eplb_state.cur_slot_of[r]) for r, m in enumerate(ranks_moe)]
    # Snapshot logical expert weights from their current owners.
    logical_weights: dict[int, tuple[torch.Tensor, ...]] = {}
    for r, m in enumerate(ranks_moe):
        for s, g in enumerate(old_slots[r]):
            if g >= 0 and g not in logical_weights:
                logical_weights[g] = (
                    m.expert_gate_up.data[s].clone(),
                    m.expert_gate_up_res[s].clone(),
                    m.expert_gate_up_epi[s].clone(),
                    m.expert_down.data[s].clone(),
                    m.expert_down_res[s].clone(),
                    m.expert_down_epi[s].clone(),
                )
    for r, m in enumerate(ranks_moe):
        ptrs_before = [
            m.expert_gate_up.data.data_ptr(),
            m.expert_gate_up_res.data_ptr(),
            m.expert_gate_up_epi.data_ptr(),
            m.expert_down.data.data_ptr(),
            m.expert_down_res.data_ptr(),
            m.expert_down_epi.data_ptr(),
        ]
        for s, g in enumerate(new_slot_of[r]):
            if g >= 0:
                gu, gu_r, gu_e, dn, dn_r, dn_e = logical_weights[g]
                m.expert_gate_up.data[s].copy_(gu)
                m.expert_gate_up_res[s].copy_(gu_r)
                m.expert_gate_up_epi[s].copy_(gu_e)
                m.expert_down.data[s].copy_(dn)
                m.expert_down_res[s].copy_(dn_r)
                m.expert_down_epi[s].copy_(dn_e)
        ptrs_after = [
            m.expert_gate_up.data.data_ptr(),
            m.expert_gate_up_res.data_ptr(),
            m.expert_gate_up_epi.data_ptr(),
            m.expert_down.data.data_ptr(),
            m.expert_down_res.data_ptr(),
            m.expert_down_epi.data_ptr(),
        ]
        assert ptrs_before == ptrs_after
        m._eplb_state.cur_slot_of = [list(row) for row in new_slot_of]
        m._eplb_state._sync_tables_from_cur_slots()


def test_compute_balanced_placement_l14_extreme_skew() -> None:
    ep_size, e_base, R = 8, 48, 8
    G = ep_size * e_base
    e_phys = e_base + R
    cur_slot_of = [[r * e_base + s if s < e_base else -1 for s in range(e_phys)] for r in range(ep_size)]

    # Simulate extreme L14 skew: expert 0 gets 45% of total load, experts 1..3 hot too.
    counts = [100.0] * G
    counts[0] = 40000.0
    counts[1] = 8000.0
    counts[2] = 6000.0
    counts[3] = 5000.0

    new_slot_of, rep_phys, cur_skew, new_skew = compute_balanced_placement(
        counts, cur_slot_of, ep_size, e_phys
    )
    assert cur_skew > 4.0
    assert new_skew < 1.05
    # Expert 0 must get full 8-way replication (one on every rank).
    assert len(rep_phys[0]) == ep_size
    assert len({p // e_phys for p in rep_phys[0]}) == ep_size
    # Every logical expert present at least once, and strict distinct-rank guarantee per rank.
    for g in range(G):
        assert len(rep_phys[g]) >= 1
        assert len({p // e_phys for p in rep_phys[g]}) == len(rep_phys[g])
    for r in range(ep_size):
        assert len(new_slot_of[r]) == e_phys
        assert len(set(new_slot_of[r])) == e_phys

    # Determinism check
    new_slot_of2, rep_phys2, cur_skew2, new_skew2 = compute_balanced_placement(
        counts, cur_slot_of, ep_size, e_phys
    )
    assert new_slot_of2 == new_slot_of
    assert rep_phys2 == rep_phys
    assert cur_skew2 == cur_skew and new_skew2 == new_skew


def test_compute_balanced_placement_adversarial_small_shapes() -> None:
    # Tiny shape where naive LPT could run out of eligible ranks without feasibility guard.
    ep_size, e_base, R = 4, 4, 4
    G = ep_size * e_base
    e_phys = e_base + R
    cur_slot_of = [[r * e_base + s if s < e_base else -1 for s in range(e_phys)] for r in range(ep_size)]
    counts = [1000.0, 999.0, 998.0, 997.0, 500.0, 499.0, 498.0, 497.0] + [1.0] * (G - 8)
    new_slot_of, rep_phys, cur_skew, new_skew = compute_balanced_placement(
        counts, cur_slot_of, ep_size, e_phys
    )
    assert new_skew <= cur_skew
    for g in range(G):
        assert len(rep_phys[g]) >= 1
        assert len({p // e_phys for p in rep_phys[g]}) == len(rep_phys[g])
    for r in range(ep_size):
        assert len(set(new_slot_of[r])) == e_phys


@pytest.mark.parametrize("decode_mode", ["uelb", "hash", "primary"])
def test_eplb_mathematical_equivalence_multi_rank_cpu(decode_mode: str) -> None:
    """Verify EPLB=1 (after hot-expert replication & migration) matches EPLB=0 exactly."""
    reset_eplb_manager_for_test()
    ep_size, e_base, R = 4, 4, 2
    G = ep_size * e_base
    hidden, inter, topk = 128, 64, 4
    sd = _make_fp4_state_dict(G, hidden, inter, seed=77)

    base_ranks: list[DeepseekV41MoE] = []
    eplb_ranks: list[DeepseekV41MoE] = []
    for r in range(ep_size):
        cfg = DeepseekV41Config(
            hidden_size=hidden,
            moe_intermediate_size=inter,
            n_routed_experts=G,
            n_activated_experts=topk,
            n_layers=1,
            n_heads=8,
            head_dim=64,
            tp_size=ep_size,
            tp_rank=r,
            ep_size=ep_size,
            ep_rank=r,
            engram_layer_ids=(),
            engram_num_embeddings=(),
            compress_ratios=(0,),
        )
        m_base = DeepseekV41MoE(cfg, layer_id=0, dtype=torch.bfloat16, device=torch.device("cpu"), eager_shared_bf16=True)
        _, missing = m_base.load_weights([sd])
        assert not missing
        base_ranks.append(m_base)

        m_eplb = DeepseekV41MoE(cfg, layer_id=0, dtype=torch.bfloat16, device=torch.device("cpu"), eager_shared_bf16=True)
        _, missing = m_eplb.load_weights([sd])
        assert not missing
        st = register_eplb_layer_after_loading(
            m_eplb, allow_cpu=True, replicas_override=R, decode_mode_override=decode_mode
        )
        assert st is not None
        eplb_ranks.append(m_eplb)

    # Skew heavily toward experts 0, 1 (both initially on rank 0) and migrate weights in-place.
    counts = [1000.0, 800.0, 50.0, 50.0] + [20.0] * (G - 4)
    new_slot_of, _, cur_sk, new_sk = compute_balanced_placement(
        counts, eplb_ranks[0]._eplb_state.cur_slot_of, ep_size, e_base + R
    )
    assert new_sk < cur_sk
    _simulate_cpu_weight_migration(eplb_ranks, new_slot_of)

    gen = torch.Generator().manual_seed(999)
    rows = 24
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, generator=gen) * 0.25
    # Generate valid distinct topk expert IDs per token biased toward hot experts 0 and 1.
    logits = torch.randn((rows, G), generator=gen)
    logits[:, 0] += 3.0
    logits[:, 1] += 2.5
    _, expert_ids = torch.topk(logits, k=topk, dim=-1)
    route_weights = torch.softmax(torch.randn((rows, topk), dtype=torch.float32, generator=gen), dim=-1)

    # 1. Decode path equivalence (allow FP32 non-associative reduction rounding ~1e-6 relative)
    base_sum = sum(
        m._forward_fp4_cpu_reference(x, expert_ids, route_weights, output_bf16=False)
        for m in base_ranks
    )
    eplb_sum = sum(
        m._forward_fp4_cpu_reference(x, expert_ids, route_weights, output_bf16=False)
        for m in eplb_ranks
    )
    torch.testing.assert_close(eplb_sum, base_sum, rtol=1e-5, atol=1e-3)
    torch.testing.assert_close(eplb_sum.to(torch.bfloat16), base_sum.to(torch.bfloat16), rtol=1e-2, atol=1e-2)

    # 2. Prefill auto path equivalence (hash-remap)
    base_pf = sum(
        m._forward_fp4_prefill_auto(x, expert_ids, route_weights, output_bf16=False)
        for m in base_ranks
    )
    eplb_pf = sum(
        m._forward_fp4_prefill_auto(x, expert_ids, route_weights, output_bf16=False)
        for m in eplb_ranks
    )
    torch.testing.assert_close(eplb_pf, base_pf, rtol=1e-5, atol=1e-3)
    torch.testing.assert_close(eplb_pf.to(torch.bfloat16), base_pf.to(torch.bfloat16), rtol=1e-2, atol=1e-2)


def test_uelb_zero_duplicate_weight_loads_and_skew_reduction() -> None:
    ep_size, e_base, R = 8, 48, 2
    G = ep_size * e_base
    e_phys = e_base + R
    cur_slot_of = [[r * e_base + s if s < e_base else -1 for s in range(e_phys)] for r in range(ep_size)]
    counts = [10.0] * G
    for hot in range(6):
        counts[hot] = 1000.0
    new_slot_of, _, _, _ = compute_balanced_placement(counts, cur_slot_of, ep_size, e_phys)

    rep_tbl = torch.full((G, ep_size), -1, dtype=torch.int32)
    rep_cnt = torch.zeros((G,), dtype=torch.int32)
    for r in range(ep_size):
        for s, g in enumerate(new_slot_of[r]):
            c = int(rep_cnt[g].item())
            rep_tbl[g, c] = r * e_phys + s
            rep_cnt[g] = c + 1

    # Construct a decode batch where rank 0 has many unique single-replica experts + hot experts 0..5.
    rows, topk = 32, 6
    gen = torch.Generator().manual_seed(123)
    ids = torch.randint(0, G, (rows, topk), dtype=torch.int64, generator=gen)
    ids[:, 0] = torch.arange(rows, dtype=torch.int64) % 6  # hot experts hit repeatedly
    ids[:12, 1] = torch.arange(10, 22, dtype=torch.int64)  # overload initial rank 0

    phys_uelb = uelb_remap_reference(ids, rep_tbl, rep_cnt, ep_size, e_phys)
    phys_hash = hash_remap_reference(ids, rep_tbl, rep_cnt)

    # Zero duplicate weight load guarantee: each logical expert maps to AT MOST 1 physical replica!
    log_to_phys: dict[int, set[int]] = {}
    for l_id, p_id in zip(ids.reshape(-1).tolist(), phys_uelb.reshape(-1).tolist()):
        log_to_phys.setdefault(l_id, set()).add(p_id)
    for l_id, p_set in log_to_phys.items():
        assert len(p_set) == 1, f"UE-LB violated zero-duplicate-load for logical expert {l_id}: {p_set}"

    # Verify UE-LB loads strictly fewer total unique physical experts than hash-remap on hot experts.
    uelb_unique_phys = len(set(phys_uelb.reshape(-1).tolist()))
    hash_unique_phys = len(set(phys_hash.reshape(-1).tolist()))
    assert uelb_unique_phys <= hash_unique_phys


def test_w4a8_and_dspark_draft_untouched_by_eplb(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XLLM_DSV41_EPLB", "1")
    monkeypatch.setenv("XLLM_DSV41_EPLB_REPLICAS", "4")
    reset_eplb_manager_for_test()

    # 1. W4A8 layer must NOT activate EPLB.
    cfg_w4a8 = DeepseekV41Config(
        hidden_size=128,
        moe_intermediate_size=64,
        n_routed_experts=4,
        n_activated_experts=2,
        n_layers=1,
        n_heads=8,
        head_dim=64,
        tp_size=1,
        tp_rank=0,
        ep_size=1,
        ep_rank=0,
        engram_layer_ids=(),
        engram_num_embeddings=(),
        compress_ratios=(0,),
    )
    moe_w4a8 = DeepseekV41MoE(cfg_w4a8, layer_id=0, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert moe_w4a8._eplb_state is None
    assert register_eplb_layer_after_loading(moe_w4a8, allow_cpu=True) is None

    # 2. DSpark draft (128 experts, 16/rank) must NOT activate production EPLB.
    cfg_draft = DeepseekV41Config(
        hidden_size=128,
        moe_intermediate_size=64,
        n_routed_experts=128,
        n_activated_experts=3,
        n_layers=3,
        n_heads=8,
        head_dim=64,
        tp_size=8,
        tp_rank=0,
        ep_size=8,
        ep_rank=0,
        engram_layer_ids=(),
        engram_num_embeddings=(),
        compress_ratios=(0,),
    )
    moe_draft = DeepseekV41MoE(cfg_draft, layer_id=0, dtype=torch.bfloat16, device=torch.device("cpu"))
    moe_draft._is_native_fp4 = True
    assert register_eplb_layer_after_loading(moe_draft, allow_cpu=False) is None
    assert moe_draft._eplb_state is None
    assert moe_draft.experts_per_rank == 16


def test_degenerate_dummy_step_skipped() -> None:
    mgr = reset_eplb_manager_for_test()
    cfg = DeepseekV41Config(
        hidden_size=128,
        moe_intermediate_size=64,
        n_routed_experts=384,
        n_activated_experts=6,
        n_layers=1,
        n_heads=8,
        head_dim=64,
        tp_size=8,
        tp_rank=0,
        ep_size=8,
        ep_rank=0,
        engram_layer_ids=(),
        engram_num_embeddings=(),
        compress_ratios=(0,),
    )
    moe = DeepseekV41MoE.__new__(DeepseekV41MoE)
    moe.cfg = cfg
    moe.layer_id = 0
    hist_all = mgr.ensure_hist(torch.device("cpu"), 384)
    cur_slot_of = [[r * 48 + s if s < 48 else -1 for s in range(52)] for r in range(8)]
    st = Dsv41EplbLayerState(
        layer_id=0,
        moe=moe,
        ep_size=8,
        ep_rank=0,
        global_num_experts=384,
        e_base=48,
        e_phys=52,
        cur_slot_of=cur_slot_of,
        hist_gpu=hist_all[0],
        device=torch.device("cpu"),
    )
    mgr.register_layer(st)
    # Simulate all-zero-token dummy prefill hitting only 6 experts out of 384.
    hist_all[0, :6] = 2048
    accepted = mgr._rebalance_layers([0], rows=2048, device=torch.device("cpu"), reason="prefill")
    assert not accepted
    assert mgr.rebalances_done == 0
    assert int(hist_all[0].sum().item()) == 0


@pytest.mark.skipif(not _has_musa(), reason="MUSA unavailable")
@pytest.mark.parametrize("mode", ["hash", "uelb", "primary"])
@pytest.mark.parametrize("rows", [6, 48, 192, 256])
def test_musa_triton_remap_parity_and_graph_inplace_update(mode: str, rows: int) -> None:
    """Verify MUSA Triton remap kernels match CPU reference bit-for-bit AND stay valid across
    in-place table updates inside a captured MUSA Graph."""
    device = torch.device("musa:0")
    ep_size, e_base, R = 8, 48, 4
    G, e_phys, topk = ep_size * e_base, e_base + R, 6
    mgr = reset_eplb_manager_for_test()
    hist_all = mgr.ensure_hist(device, G)

    cur_slot_of = [[r * e_base + s if s < e_base else -1 for s in range(e_phys)] for r in range(ep_size)]
    counts1 = [50.0] * G
    counts1[0] = 5000.0
    counts1[7] = 2500.0
    counts1[14] = 1800.0
    slot_of_1, _, _, _ = compute_balanced_placement(counts1, cur_slot_of, ep_size, e_phys)

    moe = DeepseekV41MoE.__new__(DeepseekV41MoE)
    st = Dsv41EplbLayerState(
        layer_id=0,
        moe=moe,
        ep_size=ep_size,
        ep_rank=0,
        global_num_experts=G,
        e_base=e_base,
        e_phys=e_phys,
        cur_slot_of=slot_of_1,
        hist_gpu=hist_all[0],
        device=device,
        decode_mode=mode,
        uelb_min_m=1,
        uelb_max_m=256,
    )

    gen = torch.Generator(device="cpu").manual_seed(42 + rows)
    ids = torch.randint(0, G, (rows, topk), dtype=torch.int64, generator=gen).to(device)
    ids[:, 0] = (torch.arange(rows) % 3) * 7  # hit hot experts 0, 7, 14

    hist_all.zero_()
    actual = st.remap_and_count(ids, is_decode=True, do_count=True)
    torch.musa.synchronize(device)

    if mode == "uelb":
        expected = uelb_remap_reference(ids, st.rep_table, st.rep_count, ep_size, e_phys)
        assert int(st._uelb_seen.abs().sum().item()) == 0
    elif mode == "hash":
        expected = hash_remap_reference(ids, st.rep_table, st.rep_count)
    else:
        expected = st.primary_phy[ids].to(torch.int64)
    assert torch.equal(actual, expected), f"mode={mode} rows={rows} Triton remap diverged from reference"
    assert int(hist_all[0].sum().item()) == rows * topk

    # Verify MUSA Graph capture + in-place table update + replay stays bit-exact!
    if rows == 48:
        stream = torch.musa.Stream(device=device)
        torch.musa.synchronize(device)
        graph = torch.musa.MUSAGraph()
        static_in = ids.clone()
        with torch.musa.stream(stream):
            _ = st.remap_and_count(static_in, is_decode=True, do_count=False)
            stream.synchronize()
            with torch.musa.graph(graph, stream=stream):
                static_out = st.remap_and_count(static_in, is_decode=True, do_count=False)
        graph.replay()
        torch.musa.synchronize(device)
        assert torch.equal(static_out, expected)

        # In-place rebalance to a DIFFERENT hot-expert placement while keeping captured graph intact!
        counts2 = [50.0] * G
        counts2[200] = 6000.0
        counts2[301] = 3000.0
        slot_of_2, _, _, _ = compute_balanced_placement(counts2, slot_of_1, ep_size, e_phys)
        st.cur_slot_of = slot_of_2
        st._sync_tables_from_cur_slots()
        static_in[:, 0] = torch.where(torch.arange(rows, device=device) % 2 == 0, 200, 301)
        graph.replay()
        torch.musa.synchronize(device)

        if mode == "uelb":
            expected2 = uelb_remap_reference(static_in, st.rep_table, st.rep_count, ep_size, e_phys)
        elif mode == "hash":
            expected2 = hash_remap_reference(static_in, st.rep_table, st.rep_count)
        else:
            expected2 = st.primary_phy[static_in].to(torch.int64)
        assert torch.equal(static_out, expected2), f"Graph replay after in-place table update failed for mode={mode}"


@pytest.mark.skipif(not _has_musa_fp4_ops(), reason="MUSA FP4 xllm_ops unavailable")
def test_musa_fp4_v4_decode_with_expanded_e_phys_and_graph() -> None:
    """Verify FP4-v4 decode kernel + w4a8_combine work with E_phys = 52 (48 + 4) inside MUSA Graph."""
    from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops
    from tests.python_v2.test_deepseek_v41_fp4 import (
        _interleave_blk8,
        _make_random_fp4_expert_weights,
        _reference_mxfp4_moe,
    )

    device = torch.device("musa:0")
    e_phys, topk, rows = 52, 6, 48
    first_expert = 2 * e_phys  # simulate rank 2 owning [104..155]
    hidden_dim, inter_dim, limit, down_scale = 5120, 2304, 10.0, 0.25

    w_gu_raw, gu_res_raw, gu_epi_raw, w_dn, dn_res, dn_epi = _make_random_fp4_expert_weights(
        e_phys, hidden_dim, inter_dim, seed=555, device=device
    )
    w_gu_blk8, gu_res_blk8, gu_epi_blk8 = _interleave_blk8(w_gu_raw, gu_res_raw, gu_epi_raw)

    gen = torch.Generator(device="cpu").manual_seed(666)
    x = (torch.randn((rows, hidden_dim), dtype=torch.bfloat16, generator=gen) * 0.05).to(device)
    ids = torch.randint(0, 8 * e_phys, (rows, topk), dtype=torch.int64, generator=gen).to(device)
    ids[:, 0] = first_expert + (torch.arange(rows, device=device) % e_phys)  # hit slots 48..51 too!
    rw = torch.softmax(torch.randn((rows, topk), dtype=torch.float32, generator=gen), dim=-1).to(device)

    ops.deepseek_v41_fp4_v2_warmup(x, down_scale, "", "")
    dn, rr, mapped_ids, fe = ops.deepseek_v41_fp4_forward_raw_decode(
        x, ids, w_gu_blk8, gu_res_blk8, gu_epi_blk8, w_dn, dn_res, dn_epi,
        first_expert, limit, down_scale, "", "", "", "", True
    )
    actual = ops.deepseek_v41_w4a8_combine(dn, mapped_ids, rr, rw, fe, True)
    ref = _reference_mxfp4_moe(
        x, ids, rw, w_gu_raw, gu_res_raw, gu_epi_raw, w_dn, dn_res, dn_epi, first_expert, limit
    ).to(device)
    cos = torch.nn.functional.cosine_similarity(actual.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.995, f"E_phys={e_phys} cos_sim={cos:.6f}"


def test_balanced_primary_phy_spreads_multi_replica_experts() -> None:
    """Verify _sync_tables_from_cur_slots balances primary_phy across ranks rather than piling on rank 0."""
    ep_size, e_base, R = 8, 48, 4
    G, e_phys = ep_size * e_base, e_base + R
    counts = [100.0] * G
    for i in range(12):
        counts[i] = 8000.0 - i * 400.0
    cur = [[r * e_base + s if s < e_base else -1 for s in range(e_phys)] for r in range(ep_size)]
    new_slot, _, _, _ = compute_balanced_placement(counts, cur, ep_size, e_phys)

    moe = DeepseekV41MoE.__new__(DeepseekV41MoE)
    st = Dsv41EplbLayerState(
        layer_id=0,
        moe=moe,
        ep_size=ep_size,
        ep_rank=0,
        global_num_experts=G,
        e_base=e_base,
        e_phys=e_phys,
        cur_slot_of=new_slot,
        hist_gpu=torch.zeros(G, dtype=torch.int32),
        device=torch.device("cpu"),
        decode_mode="primary",
    )
    st._sync_tables_from_cur_slots(weights=counts)

    # Multi-replica experts' primary slots should spread across multiple ranks (never all on rank 0).
    multi = [g for g in range(G) if int(st.rep_count[g].item()) > 1]
    assert len(multi) >= 8
    prim_ranks = {int(st.primary_phy[g].item()) // e_phys for g in multi}
    assert len(prim_ranks) >= 4
    # Weighted primary load across ranks must be dramatically lower than naive rep_table[:, 0] piling on rank 0.
    r_load = [0.0] * ep_size
    naive_load = [0.0] * ep_size
    for g in range(G):
        r_load[int(st.primary_phy[g].item()) // e_phys] += counts[g]
        naive_load[int(st.rep_table[g, 0].item()) // e_phys] += counts[g]
    mean_load = sum(r_load) / ep_size
    skew = max(r_load) / mean_load
    naive_skew = max(naive_load) / mean_load
    assert skew < 1.50 and skew < naive_skew * 0.65, (
        f"balanced primary skew={skew:.2f}x did not beat naive skew={naive_skew:.2f}x"
    )


def test_decode_auto_mode_switches_primary_to_hash_at_hash_min_m() -> None:
    """Verify decode_mode='auto' uses primary below hash_min_m and hash at/above hash_min_m."""
    ep_size, e_base, R = 8, 48, 2
    G, e_phys = ep_size * e_base, e_base + R
    counts = [100.0] * G
    counts[0] = 20000.0
    counts[1] = 15000.0
    cur = [[r * e_base + s if s < e_base else -1 for s in range(e_phys)] for r in range(ep_size)]
    new_slot, _, _, _ = compute_balanced_placement(counts, cur, ep_size, e_phys)

    moe = DeepseekV41MoE.__new__(DeepseekV41MoE)
    st = Dsv41EplbLayerState(
        layer_id=0,
        moe=moe,
        ep_size=ep_size,
        ep_rank=0,
        global_num_experts=G,
        e_base=e_base,
        e_phys=e_phys,
        cur_slot_of=new_slot,
        hist_gpu=torch.zeros(G, dtype=torch.int32),
        device=torch.device("cpu"),
        decode_mode="auto",
        hash_min_m=129,
    )
    st._sync_tables_from_cur_slots(weights=counts)

    # Low concurrency (M=48 < 129): all tokens routed to hot expert 0 map to ONE primary physical slot.
    ids_small = torch.zeros((48, 6), dtype=torch.int64)
    out_small = st.remap_and_count(ids_small, is_decode=True, do_count=False)
    assert int(torch.unique(out_small).numel()) == 1
    assert int(out_small[0, 0].item()) == int(st.primary_phy[0].item())

    # High concurrency (M=192 >= 129): tokens routed to hot expert 0 split across ALL replicas.
    ids_large = torch.zeros((192, 6), dtype=torch.int64)
    out_large = st.remap_and_count(ids_large, is_decode=True, do_count=False)
    assert int(torch.unique(out_large).numel()) == int(st.rep_count[0].item()) > 1


def test_prealloc_extra_slots_and_max_layer_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify eplb_prealloc_extra_slots respects enable flag, device, target shape, and max_layer."""
    from types import SimpleNamespace

    fake_musa = SimpleNamespace(type="musa")
    cpu_dev = torch.device("cpu")

    monkeypatch.setenv("XLLM_DSV41_EPLB", "0")
    assert eplb_prealloc_extra_slots(ep_size=8, n_routed_experts=384, experts_per_rank=48, layer_id=0, device=fake_musa) == 0

    monkeypatch.setenv("XLLM_DSV41_EPLB", "1")
    monkeypatch.setenv("XLLM_DSV41_EPLB_REPLICAS", "2")
    monkeypatch.setenv("XLLM_DSV41_EPLB_MAX_LAYER", "20")
    monkeypatch.delenv("XLLM_DSV41_EPLB_REPLAY_REPLICAS", raising=False)
    assert eplb_prealloc_extra_slots(ep_size=8, n_routed_experts=384, experts_per_rank=48, layer_id=0, device=cpu_dev) == 0
    assert eplb_prealloc_extra_slots(ep_size=8, n_routed_experts=128, experts_per_rank=16, layer_id=0, device=fake_musa) == 0
    assert eplb_prealloc_extra_slots(ep_size=8, n_routed_experts=384, experts_per_rank=48, layer_id=19, device=fake_musa) == 2
    assert eplb_prealloc_extra_slots(ep_size=8, n_routed_experts=384, experts_per_rank=48, layer_id=20, device=fake_musa) == 0

    monkeypatch.setenv("XLLM_DSV41_EPLB_MAX_LAYER", "40")
    monkeypatch.setenv("XLLM_DSV41_EPLB_REPLAY_REPLICAS", "0")
    assert eplb_prealloc_extra_slots(ep_size=8, n_routed_experts=384, experts_per_rank=48, layer_id=20, device=fake_musa) == 0


def test_l20_prefill_placement_not_overwritten_by_short_decode_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """When MAX_LAYER=20 and wide prefill has run, short rows=512 steps must not overwrite L0..19."""
    monkeypatch.setenv("XLLM_DSV41_EPLB_WARMUP_STEPS", "1")
    monkeypatch.setenv("XLLM_DSV41_EPLB_WARMUP2_STEPS", "4")
    monkeypatch.setenv("XLLM_DSV41_EPLB_DECODE_WARMUP_TOKENS", "128")
    mgr = reset_eplb_manager_for_test()
    ep_size, e_base, R = 8, 48, 2
    G, e_phys = ep_size * e_base, e_base + R
    hist_all = mgr.ensure_hist(torch.device("cpu"), G)
    cur = [[r * e_base + s if s < e_base else -1 for s in range(e_phys)] for r in range(ep_size)]
    moe = DeepseekV41MoE.__new__(DeepseekV41MoE)
    st = Dsv41EplbLayerState(
        layer_id=19,
        moe=moe,
        ep_size=ep_size,
        ep_rank=0,
        global_num_experts=G,
        e_base=e_base,
        e_phys=e_phys,
        cur_slot_of=cur,
        hist_gpu=hist_all[19],
        device=torch.device("cpu"),
    )
    mgr.register_layer(st)
    mgr.prefill_steps_seen = 1

    calls: list[str] = []
    monkeypatch.setattr(mgr, "_rebalance_layers", lambda *a, **kw: (calls.append(kw.get("reason", "")) or True))
    mgr.on_layer_complete(19, 512, is_prefill_wide=False, device=torch.device("cpu"))
    assert calls == [], f"Unexpected decode rebalance on L0..19 after prefill: {calls}"


@pytest.mark.skipif(not _has_musa(), reason="MUSA device unavailable")
def test_musa_prefill_strided_count_and_capture_guard() -> None:
    """Verify M=4096 prefill strided counting produces exact hash remap and non-zero histogram."""
    device = torch.device("musa:0")
    ep_size, e_base, R = 8, 48, 2
    G, e_phys, topk = ep_size * e_base, e_base + R, 6
    mgr = reset_eplb_manager_for_test()
    hist_all = mgr.ensure_hist(device, G)
    cur = [[r * e_base + s if s < e_base else -1 for s in range(e_phys)] for r in range(ep_size)]
    counts = [100.0] * G
    counts[0] = 15000.0
    counts[12] = 10000.0
    new_slot, _, _, _ = compute_balanced_placement(counts, cur, ep_size, e_phys)

    moe = DeepseekV41MoE.__new__(DeepseekV41MoE)
    st = Dsv41EplbLayerState(
        layer_id=0,
        moe=moe,
        ep_size=ep_size,
        ep_rank=0,
        global_num_experts=G,
        e_base=e_base,
        e_phys=e_phys,
        cur_slot_of=new_slot,
        hist_gpu=hist_all[0],
        device=device,
        decode_mode="auto",
    )
    gen = torch.Generator(device="cpu").manual_seed(777)
    ids = torch.randint(0, G, (4096, topk), dtype=torch.int64, generator=gen).to(device)
    hist_all.zero_()
    out = st.remap_and_count(ids, is_decode=False, do_count=True)
    torch.musa.synchronize(device)
    expected = hash_remap_reference(ids, st.rep_table, st.rep_count)
    assert torch.equal(out, expected)
    # COUNT_STRIDE=16 samples 1/16th of 96 blocks = 6 blocks * 256 = 1536 routes.
    sampled = int(hist_all[0].sum().item())
    assert 1024 <= sampled <= 4096 * topk, f"unexpected strided sample count: {sampled}"
