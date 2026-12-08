from pathlib import Path
import sys

sdk_inc = Path(sys.argv[1])
src_mu = Path(sys.argv[2])
out_root = Path(sys.argv[3])

orig_hpp = (sdk_inc / "mate/gemm/deep_gemm/mp31_masked_moe_gemm_mixed_dtype.hpp").read_text()
orig_sched = (sdk_inc / "mate/gemm/deep_gemm/mp31_scheduler.hpp").read_text()
orig_mu = src_mu.read_text()

# Reuse already-patched scheduler from 16x256_s3_lookup
patched_sched = (out_root / "16x256_s3_lookup/mate/gemm/deep_gemm/mp31_scheduler.hpp").read_text()

# Variants: (name, BM, BN, stages, mma_m, mma_n, num_cons, b_outer_hint, sched_group)
variants = [
    ("16x256_s4_lookup",      16, 256, 4, 16, 64, 4, "CACHE_NONE",    4),
    ("16x256_s4_norm_lookup", 16, 256, 4, 16, 64, 4, "CACHE_NORMAL",  4),
    ("16x256_s4_g1_lookup",   16, 256, 4, 16, 64, 4, "CACHE_NONE",    1),
    ("16x128_s4_lookup",      16, 128, 4, 16, 64, 2, "CACHE_NONE",    4),
    ("16x128_s5_lookup",      16, 128, 5, 16, 64, 2, "CACHE_NONE",    4),
    ("16x128_s4_g1_lookup",   16, 128, 4, 16, 64, 2, "CACHE_NONE",    1),
    ("32x256_s4_lookup",      32, 256, 4, 32, 128, 2, "CACHE_NONE",   4),
]

for name, bm, bn, st, mm, mn, nc, b_hint, sg in variants:
    vdir = out_root / name
    hdir = vdir / "mate/gemm/deep_gemm"
    hdir.mkdir(parents=True, exist_ok=True)

    k = (out_root / "16x256_s3_lookup/mate/gemm/deep_gemm/mp31_masked_moe_gemm_mixed_dtype.hpp").read_text()
    # Relax Stages assert
    k = k.replace("Stages >= 2 && Stages <= 3", "Stages >= 2 && Stages <= 6")
    # Patch MMA op, AtomLayout, NumConsumerWarpSquads
    k = k.replace("ss_op_selector<ElementMmaA, ElementB, float, TileShape, SqmmaMajorA, SqmmaMajorB, _16, _64>());",
                  f"ss_op_selector<ElementMmaA, ElementB, float, TileShape, SqmmaMajorA, SqmmaMajorB, _{mm}, _{mn}>());")
    k = k.replace("using AtomLayout = decltype(make_layout(Shape<_1, Int<4>, _1>{}, LayoutRight{}));",
                  f"using AtomLayout = decltype(make_layout(Shape<_1, Int<{nc}>, _1>{{}}, LayoutRight{{}}));")
    k = k.replace("static constexpr uint32_t NumConsumerWarpSquads  = 4;",
                  f"static constexpr uint32_t NumConsumerWarpSquads  = {nc};")
    k = k.replace("static constexpr TME::CacheHint TmeBOuterHint      = TME::CacheHint::CACHE_NONE;",
                  f"static constexpr TME::CacheHint TmeBOuterHint      = TME::CacheHint::{b_hint};")
    k = k.replace("static constexpr uint32_t Num1DBlocksPerSchedulerGroup = 4;",
                  f"static constexpr uint32_t Num1DBlocksPerSchedulerGroup = {sg};")

    mu = orig_mu
    mu = mu.replace("Int<32>, mute::Int<256>, mute::Int<256>", f"Int<{bm}>, mute::Int<{bn}>, mute::Int<256>")
    mu = mu.replace("kStages = 3", f"kStages = {st}")

    (hdir / "mp31_masked_moe_gemm_mixed_dtype.hpp").write_text(k)
    (hdir / "mp31_scheduler.hpp").write_text(patched_sched)
    (vdir / "kernel.mu").write_text(mu)
    print(f"Generated {name}")
