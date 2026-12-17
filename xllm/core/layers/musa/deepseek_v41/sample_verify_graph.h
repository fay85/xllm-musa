/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once

#include <c10/core/StreamGuard.h>
#include <glog/logging.h>
#include <torch/torch.h>
#include <torch_musa/csrc/core/MUSACachingAllocator.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <shared_mutex>
#include <tuple>
#include <utility>

#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/layers/musa/deepseek_v41/graph_pool_shared.h"
#include "core/platform/cuda/device_capture_lock.h"
#include "core/platform/musa/musa_graph_handle.h"

namespace xllm::layer {

// Wave 4D: Tiny static MUSA Graph fusing non-greedy speculative sampling +
// Tree-2B/Tree-2L/linear rejection verification into ONE replay with ONLY 1
// TP8 IPC AllGather barrier (using stateless Philox-4x32-10 TP8-synced RNG to
// eliminate torch::rand + 2nd IPC barrier + ~10 eager launches/allocs per step).
// Strictly env-gated (XLLM_DSV41_W4_SAMPLE_VERIFY_GRAPH), <=32 entries (<3 MB),
// zero touch on greedy paths, transparent eager fallback on any edge case.
class DeepseekV41SampleVerifyGraph final {
 public:
  static constexpr int64_t kMaxEntries = 64;

  struct Output {
    torch::Tensor next_tokens;       // [B, Q] int64 (device static view)
    torch::Tensor branch_b_wins;     // [B] int64 (device static view)
    torch::Tensor bonus_next_tokens; // [M] int64 (unused by verify, kept alive)
    torch::Tensor slot_ids_dev;      // [B] int32 (device static view, W5D)
  };

  DeepseekV41SampleVerifyGraph() = default;

  static bool enabled() {
    static const bool on = []() {
      const char* e = std::getenv("XLLM_DSV41_W4_SAMPLE_VERIFY_GRAPH");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
  }

  void ensure_seed(ProcessGroup* tp_group, const torch::Device& dev) {
    if (seed_ready_) return;
    uint64_t seed = 0;
    const int32_t rank = (tp_group != nullptr) ? tp_group->rank() : 0;
    if (rank == 0) {
      if (const char* e = std::getenv("XLLM_DSV41_W4_RNG_SEED");
          e != nullptr && e[0] != '\0') {
        seed = static_cast<uint64_t>(std::strtoull(e, nullptr, 0));
      } else {
        std::random_device rd;
        seed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        if (seed == 0) seed = 0x9E3779B97F4A7C15ULL;
      }
    }
    if (tp_group != nullptr && tp_group->world_size() > 1) {
      torch::Tensor t = torch::empty(
          {2}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
      if (rank == 0) {
        torch::Tensor h = torch::empty(
            {2}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
        h.data_ptr<int64_t>()[0] = static_cast<int64_t>(seed & 0xFFFFFFFFULL);
        h.data_ptr<int64_t>()[1] = static_cast<int64_t>(seed >> 32);
        t.copy_(h, /*non_blocking=*/false);
      }
      tp_group->broadcast(t, /*root_rank=*/0);
      torch::Tensor h = t.to(torch::kCPU);
      const uint64_t lo = static_cast<uint64_t>(h.data_ptr<int64_t>()[0]) & 0xFFFFFFFFULL;
      const uint64_t hi = static_cast<uint64_t>(h.data_ptr<int64_t>()[1]) & 0xFFFFFFFFULL;
      seed = (hi << 32) | lo;
    }
    rng_seed_ = seed;
    seed_ready_ = true;
    LOG(INFO) << "V41_W4_SAMPLE_VERIFY_GRAPH_RNG_SEED_SYNCED rank=" << rank
              << " world=" << (tp_group ? tp_group->world_size() : 1)
              << " seed_lo=0x" << std::hex << static_cast<uint32_t>(seed & 0xFFFFFFFFULL)
              << std::dec;
  }

  // Returns std::nullopt if not eligible or graph capture unavailable (caller falls back to eager).
  std::optional<Output> run(
      torch::Tensor& local_logits,              // [B*Q, V_local] BF16 contiguous
      const torch::Tensor& draft_token_ids,     // [B, K] int64 device
      const torch::Tensor& val_positions,       // [B*Q] int64/int32 device or cpu
      const SamplingParameters& seq_sp,         // [B] CPU (or device) sampling params
      int64_t B,
      int64_t Q,
      int64_t max_top_k,
      ProcessGroup* tp_group,
      const torch::Tensor& penalty_table = torch::Tensor()) {
    if (!enabled() || B <= 0 || B > 16 || (Q != 6 && Q != 8 && Q != 10) ||
        max_top_k < 1 || max_top_k > 256) {
      return std::nullopt;
    }
    const int64_t M = B * Q;
    const int64_t K = Q - 1;
    if (!local_logits.defined() || local_logits.dim() != 2 ||
        local_logits.size(0) != M ||
        local_logits.scalar_type() != torch::kBFloat16 ||
        !local_logits.is_contiguous()) {
      return std::nullopt;
    }
    if (!draft_token_ids.defined() || draft_token_ids.dim() != 2 ||
        draft_token_ids.size(0) != B || draft_token_ids.size(1) != K ||
        draft_token_ids.scalar_type() != torch::kInt64) {
      return std::nullopt;
    }
    if (!val_positions.defined() || val_positions.numel() != M ||
        (val_positions.scalar_type() != torch::kInt64 &&
         val_positions.scalar_type() != torch::kInt32)) {
      return std::nullopt;
    }
    // Support BOTH device-resident SHM seq-level sampling params (live TP8
    // workers, zero D2H/H2D via 1-block v13_w5_svg_pack_params) AND CPU params
    // (single-process / unit tests, 1-shot pinned-ring H2D).
    const auto dev_chk = local_logits.device();
    auto ok_dev = [&](const torch::Tensor& t) -> bool {
      return !t.defined() || t.is_cpu() || t.device() == dev_chk;
    };
    if (!ok_dev(seq_sp.top_k) || !ok_dev(seq_sp.top_p) ||
        !ok_dev(seq_sp.temperatures) || !ok_dev(seq_sp.do_sample)) {
      return std::nullopt;
    }
    const bool use_penalty_table = seq_sp.penalty_slot_ids.defined();
    if (use_penalty_table) {
      if (!penalty_table.defined() || penalty_table.dim() != 2 ||
          penalty_table.size(1) != local_logits.size(1) ||
          penalty_table.scalar_type() != torch::kInt16 ||
          !penalty_table.is_contiguous() ||
          penalty_table.device() != dev_chk) {
        return std::nullopt;
      }
      if (!ok_dev(seq_sp.penalty_slot_ids) ||
          seq_sp.penalty_slot_ids.numel() < B ||
          seq_sp.penalty_slot_ids.scalar_type() != torch::kInt32) {
        return std::nullopt;
      }
      if (!ok_dev(seq_sp.frequency_penalties) ||
          !ok_dev(seq_sp.presence_penalties) ||
          !ok_dev(seq_sp.repetition_penalties)) {
        return std::nullopt;
      }
    }

    const int64_t world =
        (tp_group != nullptr && tp_group->world_size() > 1)
            ? tp_group->world_size()
            : int64_t{1};
    const int64_t k_pad = std::min<int64_t>(256, (max_top_k + 1) & ~int64_t{1});
    if (world * k_pad > 2048) {
      return std::nullopt;
    }
    const auto dev = local_logits.device();
    ensure_seed(tp_group, dev);

    const uintptr_t logits_ptr = reinterpret_cast<uintptr_t>(local_logits.data_ptr());
    const int32_t pos_i32 = (val_positions.scalar_type() == torch::kInt32) ? 1 : 0;
    const uintptr_t pen_tbl_ptr =
        use_penalty_table
            ? reinterpret_cast<uintptr_t>(penalty_table.data_ptr())
            : uintptr_t{0};
    const Key key{B, Q, k_pad, logits_ptr, pos_i32, pen_tbl_ptr};

    auto it = entries_.find(key);
    if (it == entries_.end()) {
      if (static_cast<int64_t>(entries_.size()) >= kMaxEntries) {
        return std::nullopt;
      }
      auto entry = allocate_entry(local_logits, B, Q, k_pad, world, pos_i32);
      if (!entry) return std::nullopt;
      it = entries_.emplace(key, std::move(entry)).first;
    }
    Entry& entry = *it->second;

    // 1. Pack all small host metadata (+ W5D penalty params/slots)
    //    into ONE <3.5 KB pinned-ring async H2D!
    const uint64_t step = ++step_counter_;
    const int32_t is_tree_2l = kernel::musa::v13_w10e_tree_2l_active_for_batch(B, Q);
    const int64_t pen_max_slots =
        use_penalty_table ? penalty_table.size(0) : int64_t{0};
    pack_and_upload_params(
        entry, seq_sp, B, Q, k_pad, step, is_tree_2l, pen_max_slots);

    // 2. Copy dynamic GPU draft_ids [B, K] and val_positions [M] into static entry slots.
    torch::Tensor d_c = draft_token_ids.is_contiguous()
                            ? draft_token_ids
                            : draft_token_ids.contiguous();
    if (d_c.device() == dev) {
      entry.draft_ids.copy_(d_c);
    } else {
      entry.draft_ids.copy_(d_c, /*non_blocking=*/true);
    }
    torch::Tensor p_c = val_positions.is_contiguous()
                            ? val_positions
                            : val_positions.contiguous();
    if (p_c.device() == dev) {
      entry.positions.copy_(p_c);
    } else {
      entry.positions.copy_(p_c, /*non_blocking=*/true);
    }

    // 3. Lazy capture on first hit for this Key (saving/restoring local_logits so
    //    temperature scaling applies EXACTLY once on the first step!).
    const torch::Tensor active_pen_tbl =
        use_penalty_table ? penalty_table : torch::Tensor();
    if (!entry.graph) {
      if (!capture_entry(
              entry, local_logits, active_pen_tbl, B, Q, k_pad, world, tp_group)) {
        entries_.erase(it);
        return std::nullopt;
      }
    }

    // 4. Replay captured Sample+AllGather+Verify graph (1 replay, 1 IPC barrier!).
    entry.graph->replay();
    return Output{entry.out_verify_tokens,
                  entry.out_bwin,
                  entry.out_sample_tokens,
                  entry.slot_b};
  }

 private:
  static inline int64_t align16(int64_t x) { return (x + 15) & ~int64_t{15}; }

  struct ParamLayout {
    int64_t off_top_k = 0;
    int64_t off_top_p = 0;
    int64_t off_temps = 0;
    int64_t off_rng_meta = 0;
    int64_t off_ds_m = 0;
    int64_t off_ds_b = 0;
    int64_t off_freq_b = 0;
    int64_t off_pres_b = 0;
    int64_t off_rep_b = 0;
    int64_t off_slot_b = 0;
    int64_t total_bytes = 0;

    static ParamLayout compute(int64_t B, int64_t M) {
      ParamLayout l;
      int64_t off = 0;
      l.off_top_k = off;    off = align16(off + M * static_cast<int64_t>(sizeof(int64_t)));
      l.off_top_p = off;    off = align16(off + M * static_cast<int64_t>(sizeof(float)));
      l.off_temps = off;    off = align16(off + M * static_cast<int64_t>(sizeof(float)));
      l.off_rng_meta = off; off = align16(off + 8 * static_cast<int64_t>(sizeof(int32_t)));
      l.off_ds_m = off;     off = align16(off + M * static_cast<int64_t>(sizeof(bool)));
      l.off_ds_b = off;     off = align16(off + B * static_cast<int64_t>(sizeof(bool)));
      l.off_freq_b = off;   off = align16(off + B * static_cast<int64_t>(sizeof(float)));
      l.off_pres_b = off;   off = align16(off + B * static_cast<int64_t>(sizeof(float)));
      l.off_rep_b = off;    off = align16(off + B * static_cast<int64_t>(sizeof(float)));
      l.off_slot_b = off;   off = align16(off + B * static_cast<int64_t>(sizeof(int32_t)));
      l.total_bytes = off;
      return l;
    }
  };

  struct Entry {
    ParamLayout layout;
    torch::Tensor param_blob;          // [total_bytes] uint8 device
    torch::Tensor top_k;               // [M] int64 view
    torch::Tensor top_p;               // [M] fp32 view
    torch::Tensor temps;               // [M] fp32 view
    torch::Tensor rng_meta;            // [8] int32 view
    torch::Tensor ds_m;                // [M] bool view
    torch::Tensor ds_b;                // [B] bool view
    torch::Tensor freq_b;              // [B] fp32 view (W5D)
    torch::Tensor pres_b;              // [B] fp32 view (W5D)
    torch::Tensor rep_b;               // [B] fp32 view (W5D)
    torch::Tensor slot_b;              // [B] int32 view (W5D)

    torch::Tensor draft_ids;           // [B, K] int64 device
    torch::Tensor positions;           // [M] int64/int32 device

    torch::Tensor packed_local;        // [M, k_pad * 2] int32 device (16B aligned)
    torch::Tensor gathered_ws;         // [world, M, k_pad * 2] int32 device (16B aligned)
    torch::Tensor out_sample_tokens;   // [M] int64 device
    torch::Tensor out_sparse_ids;      // [M, k_pad] int32 device
    torch::Tensor out_sparse_probs;    // [M, k_pad] fp32 device
    torch::Tensor out_verify_tokens;   // [B, Q] int64 device
    torch::Tensor out_bwin;            // [B] int64 device

    std::unique_ptr<MusaGraphHandle> graph;
  };

  using Key = std::tuple<int64_t, int64_t, int64_t, uintptr_t, int32_t, uintptr_t>;

  static std::unique_ptr<Entry> allocate_entry(
      const torch::Tensor& local_logits,
      int64_t B,
      int64_t Q,
      int64_t k_pad,
      int64_t world,
      int32_t pos_i32) {
    const int64_t M = B * Q;
    const int64_t K = Q - 1;
    const auto dev = local_logits.device();
    auto e = std::make_unique<Entry>();
    e->layout = ParamLayout::compute(B, M);
    e->param_blob = torch::empty(
        {e->layout.total_bytes},
        torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    auto view_blob = [&](int64_t off,
                         torch::IntArrayRef sizes,
                         torch::ScalarType dt) {
      const int64_t elem = static_cast<int64_t>(c10::elementSize(dt));
      int64_t numel = 1;
      for (int64_t d : sizes) numel *= d;
      return e->param_blob.narrow(0, off, numel * elem).view(dt).view(sizes);
    };
    e->top_k = view_blob(e->layout.off_top_k, {M}, torch::kInt64);
    e->top_p = view_blob(e->layout.off_top_p, {M}, torch::kFloat32);
    e->temps = view_blob(e->layout.off_temps, {M}, torch::kFloat32);
    e->rng_meta = view_blob(e->layout.off_rng_meta, {8}, torch::kInt32);
    e->ds_m = view_blob(e->layout.off_ds_m, {M}, torch::kBool);
    e->ds_b = view_blob(e->layout.off_ds_b, {B}, torch::kBool);
    e->freq_b = view_blob(e->layout.off_freq_b, {B}, torch::kFloat32);
    e->pres_b = view_blob(e->layout.off_pres_b, {B}, torch::kFloat32);
    e->rep_b = view_blob(e->layout.off_rep_b, {B}, torch::kFloat32);
    e->slot_b = view_blob(e->layout.off_slot_b, {B}, torch::kInt32);

    e->draft_ids = torch::empty(
        {B, K}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    e->positions = torch::empty(
        {M},
        torch::TensorOptions()
            .dtype(pos_i32 ? torch::kInt32 : torch::kInt64)
            .device(dev));
    e->packed_local = torch::empty(
        {M, k_pad * 2}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    e->gathered_ws = torch::empty(
        {world, M, k_pad * 2},
        torch::TensorOptions().dtype(torch::kInt32).device(dev));
    e->out_sample_tokens = torch::empty(
        {M}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    e->out_sparse_ids = torch::empty(
        {M, k_pad}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    e->out_sparse_probs = torch::empty(
        {M, k_pad}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    e->out_verify_tokens = torch::empty(
        {B, Q}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    e->out_bwin = torch::empty(
        {B}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    return e;
  }

  static float read_cpu_f32(const torch::Tensor& t, int64_t idx, float def_val) {
    if (!t.defined() || t.numel() == 0) return def_val;
    const int64_t i = (idx < t.numel()) ? idx : 0;
    if (t.scalar_type() == torch::kFloat32) {
      return t.const_data_ptr<float>()[i];
    }
    if (t.scalar_type() == torch::kBFloat16) {
      return static_cast<float>(t.const_data_ptr<c10::BFloat16>()[i]);
    }
    return t[i].item<float>();
  }

  static bool read_cpu_bool(const torch::Tensor& t, int64_t idx, bool def_val) {
    if (!t.defined() || t.numel() == 0) return def_val;
    const int64_t i = (idx < t.numel()) ? idx : 0;
    if (t.scalar_type() == torch::kBool) {
      return t.const_data_ptr<bool>()[i];
    }
    if (t.scalar_type() == torch::kInt32) {
      return t.const_data_ptr<int32_t>()[i] != 0;
    }
    return t[i].item<bool>();
  }

  void pack_and_upload_params(Entry& entry,
                              const SamplingParameters& seq_sp,
                              int64_t B,
                              int64_t Q,
                              int64_t k_pad,
                              uint64_t step,
                              int32_t is_tree_2l,
                              int64_t pen_max_slots) {
    const bool all_cpu =
        (!seq_sp.top_k.defined() || seq_sp.top_k.is_cpu()) &&
        (!seq_sp.top_p.defined() || seq_sp.top_p.is_cpu()) &&
        (!seq_sp.temperatures.defined() || seq_sp.temperatures.is_cpu()) &&
        (!seq_sp.do_sample.defined() || seq_sp.do_sample.is_cpu()) &&
        (!seq_sp.frequency_penalties.defined() || seq_sp.frequency_penalties.is_cpu()) &&
        (!seq_sp.presence_penalties.defined() || seq_sp.presence_penalties.is_cpu()) &&
        (!seq_sp.repetition_penalties.defined() || seq_sp.repetition_penalties.is_cpu()) &&
        (!seq_sp.penalty_slot_ids.defined() || seq_sp.penalty_slot_ids.is_cpu());
    if (!all_cpu) {
      // Live TP8 SHM path: seq_sp tensors are already on GPU. Pack all static
      // graph buffers + rng_meta in 1 tiny 1-block GPU kernel (~3 us, 0 D2H/H2D).
      kernel::musa::v13_w5_svg_pack_params(
          seq_sp.top_k,
          seq_sp.top_p,
          seq_sp.temperatures,
          seq_sp.do_sample,
          seq_sp.frequency_penalties,
          seq_sp.presence_penalties,
          seq_sp.repetition_penalties,
          seq_sp.penalty_slot_ids,
          B,
          Q,
          k_pad,
          pen_max_slots,
          static_cast<uint32_t>(rng_seed_ & 0xFFFFFFFFULL),
          static_cast<uint32_t>(rng_seed_ >> 32),
          static_cast<uint32_t>(step & 0xFFFFFFFFULL),
          static_cast<uint32_t>(step >> 32),
          is_tree_2l,
          entry.top_k,
          entry.top_p,
          entry.temps,
          entry.rng_meta,
          entry.ds_m,
          entry.ds_b,
          entry.freq_b,
          entry.pres_b,
          entry.rep_b,
          entry.slot_b);
      return;
    }
    // CPU path (single-process / unit tests): 8-slot pinned ring buffer for zero-blocking single async H2D (<3 KB).
    auto& pin = pin_ring_[(pin_seq_++) & 7u];
    if (!pin.defined() || pin.numel() < entry.layout.total_bytes) {
      pin = torch::empty(
          {std::max<int64_t>(4096, entry.layout.total_bytes)},
          torch::TensorOptions()
              .dtype(torch::kUInt8)
              .device(torch::kCPU)
              .pinned_memory(true));
    }
    uint8_t* base = pin.data_ptr<uint8_t>();
    auto* tk_dst = reinterpret_cast<int64_t*>(base + entry.layout.off_top_k);
    auto* tp_dst = reinterpret_cast<float*>(base + entry.layout.off_top_p);
    auto* tm_dst = reinterpret_cast<float*>(base + entry.layout.off_temps);
    auto* rm_dst = reinterpret_cast<uint32_t*>(base + entry.layout.off_rng_meta);
    auto* dsm_dst = reinterpret_cast<bool*>(base + entry.layout.off_ds_m);
    auto* dsb_dst = reinterpret_cast<bool*>(base + entry.layout.off_ds_b);
    auto* fp_dst = reinterpret_cast<float*>(base + entry.layout.off_freq_b);
    auto* pp_dst = reinterpret_cast<float*>(base + entry.layout.off_pres_b);
    auto* rp_dst = reinterpret_cast<float*>(base + entry.layout.off_rep_b);
    auto* sl_dst = reinterpret_cast<int32_t*>(base + entry.layout.off_slot_b);

    const torch::Tensor tk_c = seq_sp.top_k.defined() ? seq_sp.top_k.contiguous() : torch::Tensor();
    const torch::Tensor tp_c = seq_sp.top_p.defined() ? seq_sp.top_p.contiguous() : torch::Tensor();
    const torch::Tensor tm_c = seq_sp.temperatures.defined() ? seq_sp.temperatures.contiguous() : torch::Tensor();
    const torch::Tensor ds_c = seq_sp.do_sample.defined() ? seq_sp.do_sample.contiguous() : torch::Tensor();
    const torch::Tensor fp_c = seq_sp.frequency_penalties.defined() ? seq_sp.frequency_penalties.contiguous() : torch::Tensor();
    const torch::Tensor pp_c = seq_sp.presence_penalties.defined() ? seq_sp.presence_penalties.contiguous() : torch::Tensor();
    const torch::Tensor rp_c = seq_sp.repetition_penalties.defined() ? seq_sp.repetition_penalties.contiguous() : torch::Tensor();
    const torch::Tensor sl_c = seq_sp.penalty_slot_ids.defined() ? seq_sp.penalty_slot_ids.contiguous() : torch::Tensor();
    const int32_t* sl_src = (sl_c.defined() && sl_c.scalar_type() == torch::kInt32 && sl_c.numel() >= B)
                                ? sl_c.const_data_ptr<int32_t>()
                                : nullptr;

    for (int64_t b = 0; b < B; ++b) {
      int64_t tk_val = k_pad;
      if (tk_c.defined() && tk_c.numel() > 0) {
        const int64_t i = (b < tk_c.numel()) ? b : 0;
        tk_val = (tk_c.scalar_type() == torch::kInt64)
                     ? tk_c.const_data_ptr<int64_t>()[i]
                     : tk_c[i].item<int64_t>();
      }
      const float tp_val = read_cpu_f32(tp_c, b, 1.0f);
      const float tm_val = read_cpu_f32(tm_c, b, 1.0f);
      const bool ds_val = read_cpu_bool(ds_c, b, true);
      dsb_dst[b] = ds_val;
      fp_dst[b] = read_cpu_f32(fp_c, b, 0.0f);
      pp_dst[b] = read_cpu_f32(pp_c, b, 0.0f);
      rp_dst[b] = read_cpu_f32(rp_c, b, 1.0f);
      int32_t sl_val = (sl_src != nullptr) ? sl_src[b] : -1;
      if (sl_val < 0 || static_cast<int64_t>(sl_val) >= pen_max_slots) {
        sl_val = -1;
      }
      sl_dst[b] = sl_val;
      for (int64_t q = 0; q < Q; ++q) {
        const int64_t m = b * Q + q;
        tk_dst[m] = tk_val;
        tp_dst[m] = tp_val;
        tm_dst[m] = tm_val;
        dsm_dst[m] = ds_val;
      }
    }
    rm_dst[0] = static_cast<uint32_t>(rng_seed_ & 0xFFFFFFFFULL);
    rm_dst[1] = static_cast<uint32_t>(rng_seed_ >> 32);
    rm_dst[2] = static_cast<uint32_t>(step & 0xFFFFFFFFULL);
    rm_dst[3] = static_cast<uint32_t>(step >> 32);
    rm_dst[4] = static_cast<uint32_t>(is_tree_2l);
    rm_dst[5] = 0u;
    rm_dst[6] = 0u;
    rm_dst[7] = 0u;

    entry.param_blob.copy_(
        pin.narrow(0, 0, entry.layout.total_bytes), /*non_blocking=*/true);
  }

  bool run_body(Entry& entry,
                torch::Tensor& local_logits,
                const torch::Tensor& penalty_table,
                int64_t B,
                int64_t Q,
                int64_t k_pad,
                int64_t world,
                ProcessGroup* tp_group) {
    const int64_t M = B * Q;
    const int64_t vocab_offset =
        (world > 1)
            ? static_cast<int64_t>(tp_group->rank()) * local_logits.size(1)
            : int64_t{0};
    if (penalty_table.defined()) {
      kernel::musa::v13_local_penalty_topk_table_bf16_out(
          local_logits,
          vocab_offset,
          k_pad,
          penalty_table,
          entry.slot_b,
          entry.freq_b,
          entry.pres_b,
          entry.rep_b,
          entry.temps,
          B,
          Q,
          entry.packed_local);
    } else {
      kernel::musa::v13_local_topk_temp_bf16_out(
          local_logits, vocab_offset, k_pad, entry.temps, entry.packed_local);
    }

    torch::Tensor gathered_4d;
    if (world == 1) {
      gathered_4d = entry.packed_local.view({1, M, k_pad, 2});
    } else {
      auto cag = xllm::musa_allgather_custom(
          tp_group, entry.packed_local, entry.gathered_ws);
      if (!cag.has_value()) {
        return false;
      }
      gathered_4d = cag->view({world, M, k_pad, 2});
    }

    kernel::musa::v13_merge_topk_topp_sample_philox_out(
        gathered_4d,
        entry.top_k,
        entry.top_p,
        entry.ds_m,
        entry.rng_meta,
        entry.out_sample_tokens,
        entry.out_sparse_ids,
        entry.out_sparse_probs);

    kernel::musa::v13_sparse_tree_2b_rejection_verify_philox_out(
        entry.draft_ids,
        entry.out_sparse_ids.view({B, Q, k_pad}),
        entry.out_sparse_probs.view({B, Q, k_pad}),
        entry.positions,
        entry.ds_b,
        entry.rng_meta,
        entry.out_verify_tokens,
        entry.out_bwin);
    return true;
  }

  bool capture_entry(Entry& entry,
                     torch::Tensor& local_logits,
                     const torch::Tensor& penalty_table,
                     int64_t B,
                     int64_t Q,
                     int64_t k_pad,
                     int64_t world,
                     ProcessGroup* tp_group) {
    const int32_t device_index = local_logits.get_device();
    std::unique_lock<std::shared_mutex> lock(
        cuda::DeviceCaptureLock::get_instance().get_write_lock(device_index));
    const auto original = c10::musa::getCurrentMUSAStream(device_index);
    // Preserve exact real logits across warmup + capture since
    // v13_local_topk_temp_bf16_out scales local_logits in-place when temp != 1.
    torch::Tensor saved_logits = local_logits.clone();
    original.synchronize();

    if (!capture_stream_.has_value()) {
      capture_stream_ = shared_dsv41_graph_capture_stream(device_index);
    }
    const auto capture_stream = capture_stream_.value();
    if (!pool_.has_value()) {
      pool_ = shared_dsv41_graph_pool_handle(device_index);
    }

    bool ok = true;
    {
      c10::StreamGuard guard(capture_stream.unwrap());
      for (int iter = 0; iter < 2; ++iter) {
        local_logits.copy_(saved_logits);
        if (!run_body(entry, local_logits, penalty_table, B, Q, k_pad, world, tp_group)) {
          ok = false;
          break;
        }
        capture_stream.synchronize();
      }
      if (ok) {
        local_logits.copy_(saved_logits);
        capture_stream.synchronize();
        auto g = std::make_unique<MusaGraphHandle>();
        g->capture_begin(pool_.value(), musaStreamCaptureModeThreadLocal);
        ok = run_body(entry, local_logits, penalty_table, B, Q, k_pad, world, tp_group);
        g->capture_end();
        capture_stream.synchronize();
        finalize_musa_custom_allreduce_graphs();
        if (ok) {
          entry.graph = std::move(g);
        }
      }
      // Restore untouched logits before the real replay executes on `original`.
      local_logits.copy_(saved_logits);
      capture_stream.synchronize();
    }
    if (ok) {
      LOG(INFO) << "V41_W4_SAMPLE_VERIFY_GRAPH_CAPTURED B=" << B
                << " Q=" << Q << " k_pad=" << k_pad << " world=" << world
                << " pen_tbl=" << (penalty_table.defined() ? 1 : 0)
                << " entries=" << entries_.size();
    }
    return ok;
  }

  std::optional<c10::musa::MUSAStream> capture_stream_;
  std::optional<c10::musa::MempoolId_t> pool_;
  bool seed_ready_ = false;
  uint64_t rng_seed_ = 0;
  uint64_t step_counter_ = 0;
  torch::Tensor pin_ring_[8];
  uint32_t pin_seq_ = 0;
  std::map<Key, std::unique_ptr<Entry>> entries_;
};

}  // namespace xllm::layer
