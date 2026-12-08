import os, sys
from pathlib import Path

sdk_inc = Path(sys.argv[1])
src_mu = Path(sys.argv[2])
out_root = Path(sys.argv[3])

orig_hpp = (sdk_inc / "mate/gemm/deep_gemm/mp31_masked_moe_gemm_mixed_dtype.hpp").read_text()
orig_sched = (sdk_inc / "mate/gemm/deep_gemm/mp31_scheduler.hpp").read_text()
orig_mu = src_mu.read_text()

# Patch scheduler: O(1) tile_owners[256] + binary search fallback over wave_prefix
s = orig_sched
field = "  uint64_t current_iter_;"
assert s.count(field) == 1
s = s.replace(field, "  uint32_t const* tile_prefix_ = nullptr;\n  uint32_t const* tile_owners_ = nullptr;\n" + field)

entry = "  MUTLASS_DEVICE WorkTileInfo initial_work_tile_info() {"
assert s.count(entry) == 1
s = s.replace(entry, """  MUTLASS_DEVICE void set_tile_map(uint32_t const* prefix,
                                   uint32_t const* owners) {
    tile_prefix_ = prefix;
    tile_owners_ = owners;
  }

""" + entry)

anchor = "      while (true) {\n        if (current_group_idx_ >= num_groups_) return false;"
assert s.count(anchor) == 1
s = s.replace(anchor, """      if (tile_prefix_ != nullptr) {
        if (next_block_idx >= static_cast<uint64_t>(tile_prefix_[num_groups_]) * num_n_blocks_) {
          return false;
        }
        const uint32_t tile_row = static_cast<uint32_t>(next_block_idx) / num_n_blocks_;
        if (tile_row < 256u) {
          current_group_idx_ = tile_owners_[tile_row];
        } else {
          uint32_t left = 0;
          uint32_t right = num_groups_;
          while (left < right) {
            const uint32_t mid = (left + right) / 2;
            if (tile_prefix_[mid + 1] <= tile_row) {
              left = mid + 1;
            } else {
              right = mid;
            }
          }
          current_group_idx_ = left;
        }
        current_m_cumsum_ = tile_prefix_[current_group_idx_];
        num_m_blocks_ = tile_prefix_[current_group_idx_ + 1] - current_m_cumsum_;
        const uint32_t offset = static_cast<uint32_t>(next_block_idx) - current_m_cumsum_ * num_n_blocks_;
        get_swizzled_block_idx(offset, m_block_idx, n_block_idx, num_m_blocks_);
        return true;
      }
""" + anchor)

# Variants: (name, BM, BN, stages, mma_m, mma_n, num_cons)
variants = [
    ("16x256_s3_lookup", 16, 256, 3, 16, 64, 4),
    ("16x128_s3_lookup", 16, 128, 3, 16, 64, 2),
    ("16x128_s2_lookup", 16, 128, 2, 16, 64, 2),
    ("16x64_s3_lookup",  16,  64, 3, 16, 64, 1),
    ("16x64_s2_lookup",  16,  64, 2, 16, 64, 1),
    ("32x256_s3_lookup", 32, 256, 3, 32, 128, 2),
    ("32x128_s3_lookup", 32, 128, 3, 32, 128, 1),
]

for name, bm, bn, st, mm, mn, nc in variants:
    vdir = out_root / name
    hdir = vdir / "mate/gemm/deep_gemm"
    hdir.mkdir(parents=True, exist_ok=True)

    k = orig_hpp
    old_op = "ss_op_selector<ElementMmaA, ElementB, float, TileShape, SqmmaMajorA, SqmmaMajorB, _32, _128>());"
    new_op = f"ss_op_selector<ElementMmaA, ElementB, float, TileShape, SqmmaMajorA, SqmmaMajorB, _{mm}, _{mn}>());"
    assert k.count(old_op) == 1
    k = k.replace(old_op, new_op)

    old_atom = "using AtomLayout = decltype(make_layout(Shape<_1, _2, _1>{}, LayoutRight{}));"
    new_atom = f"using AtomLayout = decltype(make_layout(Shape<_1, Int<{nc}>, _1>{{}}, LayoutRight{{}}));"
    assert k.count(old_atom) == 1
    k = k.replace(old_atom, new_atom)

    old_nc = "static constexpr uint32_t NumConsumerWarpSquads  = 2;"
    new_nc = f"static constexpr uint32_t NumConsumerWarpSquads  = {nc};"
    assert k.count(old_nc) == 1
    k = k.replace(old_nc, new_nc)

    # Support num_groups <= 96 (ready for 48 local + up to 48 buddy decode slots!)
    before = "    __syncthreads();\n\n    auto work_tile = scheduler.initial_work_tile_info();"
    assert k.count(before) == 1
    lookup_code = """    __shared__ uint32_t wave_prefix[97];
    __shared__ uint32_t wave_owners[256];

    if (params.num_groups > 0 && params.num_groups <= 96 && threadIdx.x < 32) {
      const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
      uint32_t carry = 0;
      if (lane == 0) {
        wave_prefix[0] = 0;
      }
      for (uint32_t base = 0; base < static_cast<uint32_t>(params.num_groups); base += 32) {
        const uint32_t g = base + lane;
        const int32_t live = g < static_cast<uint32_t>(params.num_groups) ? __ldg(params.ptr_masked_m + g) : 0;
        const uint32_t count = (static_cast<uint32_t>(live > 0 ? live : 0) + BlockM - 1) / BlockM;
        uint32_t scan = count;
        for (uint32_t offset = 1; offset < 32; offset *= 2) {
          const uint32_t prior = __shfl_up_sync(0xffffffffu, scan, offset);
          if (lane >= offset) {
            scan += prior;
          }
        }
        const uint32_t inclusive = carry + scan;
        carry = __shfl_sync(0xffffffffu, inclusive, 31);
        if (g < static_cast<uint32_t>(params.num_groups)) {
          wave_prefix[g + 1] = inclusive;
          for (uint32_t t = inclusive - count; t < inclusive && t < 256; ++t) {
            wave_owners[t] = g;
          }
        }
      }
    }
    __syncthreads();
    if (params.num_groups > 0 && params.num_groups <= 96) {
      scheduler.set_tile_map(wave_prefix, wave_owners);
    }

    auto work_tile = scheduler.initial_work_tile_info();"""
    k = k.replace(before, lookup_code)

    mu = orig_mu
    old_tile = "Int<32>, mute::Int<256>, mute::Int<256>"
    new_tile = f"Int<{bm}>, mute::Int<{bn}>, mute::Int<256>"
    assert mu.count(old_tile) == 1
    mu = mu.replace(old_tile, new_tile)
    old_st = "kStages = 3"
    new_st = f"kStages = {st}"
    assert mu.count(old_st) == 1
    mu = mu.replace(old_st, new_st)

    (hdir / "mp31_masked_moe_gemm_mixed_dtype.hpp").write_text(k)
    (hdir / "mp31_scheduler.hpp").write_text(s)
    (vdir / "kernel.mu").write_text(mu)
    print(f"Generated {name}")
