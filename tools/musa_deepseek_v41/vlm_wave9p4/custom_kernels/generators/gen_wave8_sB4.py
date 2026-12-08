from pathlib import Path
import sys

src_mu = Path(sys.argv[1])
out_root = Path(sys.argv[2])
orig_mu = src_mu.read_text()
base_hpp = (out_root / "16x256_s3_lookup/mate/gemm/deep_gemm/mp31_masked_moe_gemm_mixed_dtype.hpp").read_text()
patched_sched = (out_root / "16x256_s3_lookup/mate/gemm/deep_gemm/mp31_scheduler.hpp").read_text()

# 1) 16x192_s4_lookup, 16x192_s3_lookup, 16x128_s6_lookup
for name, bm, bn, st, nc in [
    ("16x192_s3_lookup", 16, 192, 3, 3),
    ("16x192_s4_lookup", 16, 192, 4, 3),
    ("16x128_s6_lookup", 16, 128, 6, 2),
]:
    vdir = out_root / name
    hdir = vdir / "mate/gemm/deep_gemm"
    hdir.mkdir(parents=True, exist_ok=True)
    k = base_hpp
    k = k.replace("Stages >= 2 && Stages <= 3", "Stages >= 2 && Stages <= 6")
    k = k.replace("using AtomLayout = decltype(make_layout(Shape<_1, Int<4>, _1>{}, LayoutRight{}));",
                  f"using AtomLayout = decltype(make_layout(Shape<_1, Int<{nc}>, _1>{{}}, LayoutRight{{}}));")
    k = k.replace("static constexpr uint32_t NumConsumerWarpSquads  = 4;",
                  f"static constexpr uint32_t NumConsumerWarpSquads  = {nc};")
    mu = orig_mu.replace("Int<32>, mute::Int<256>, mute::Int<256>", f"Int<{bm}>, mute::Int<{bn}>, mute::Int<256>")
    mu = mu.replace("kStages = 3", f"kStages = {st}")
    (hdir / "mp31_masked_moe_gemm_mixed_dtype.hpp").write_text(k)
    (hdir / "mp31_scheduler.hpp").write_text(patched_sched)
    (vdir / "kernel.mu").write_text(mu)

# 2) 16x256_sB4_sA2_lookup and 16x256_sB5_sA2_lookup: decouple StagesA=2 from StagesB=4/5!
for name, st_b, st_a in [
    ("16x256_sB4_sA2_lookup", 4, 2),
    ("16x256_sB4_sA3_lookup", 4, 3),
]:
    vdir = out_root / name
    hdir = vdir / "mate/gemm/deep_gemm"
    hdir.mkdir(parents=True, exist_ok=True)
    k = base_hpp
    k = k.replace("static constexpr int  Stages             = int(Stages_);",
                  f"static constexpr int  Stages             = int(Stages_);\n  static constexpr int  StagesA            = {st_a};")
    k = k.replace("Stages >= 2 && Stages <= 3", "Stages >= 2 && Stages <= 6")
    k = k.replace("make_shape(Int<BlockM>{}, Int<BlockK>{}, Int<Stages>{})",
                  "make_shape(Int<BlockM>{}, Int<BlockK>{}, Int<StagesA>{})")
    k = k.replace("Layout<Shape<Int<BlockM>, Int<BlockK>, Int<Stages>>, Stride<Int<BlockK>, _1, Int<BlockM * BlockK>>>",
                  "Layout<Shape<Int<BlockM>, Int<BlockK>, Int<StagesA>>, Stride<Int<BlockK>, _1, Int<BlockM * BlockK>>>")
    k = k.replace("Mp31PipelineWarpSpecializedBarrierRatio<MaxBarriersPerStage, 0, Stages, Stages, Stages>",
                  "Mp31PipelineWarpSpecializedBarrierRatio<MaxBarriersPerStage, 0, StagesA, Stages, StagesA>")
    k = k.replace("using PipelineLoadA       = mutlass::Mp31PipelineTmeAsyncWarpSpecialized<Stages, BarriersPerStage>;",
                  "using PipelineLoadA       = mutlass::Mp31PipelineTmeAsyncWarpSpecialized<StagesA, BarriersPerStage>;")
    k = k.replace("using PipelineCastA       = mutlass::Mp31PipelineAsyncWarpSpecialized<Stages, BarriersPerStage>;",
                  "using PipelineCastA       = mutlass::Mp31PipelineAsyncWarpSpecialized<StagesA, BarriersPerStage>;")
    k = k.replace("ArrayEngine<ElementScaleA, cosize_v<SmemLayoutScaleA>> smem_scale_a;",
                  "ArrayEngine<ElementScaleA, IsGroupwiseScaleA ? cosize_v<SmemLayoutScaleA> : 1> smem_scale_a;")
    mu = orig_mu.replace("Int<32>, mute::Int<256>, mute::Int<256>", "Int<16>, mute::Int<256>, mute::Int<256>")
    mu = mu.replace("kStages = 3", f"kStages = {st_b}")
    (hdir / "mp31_masked_moe_gemm_mixed_dtype.hpp").write_text(k)
    (hdir / "mp31_scheduler.hpp").write_text(patched_sched)
    (vdir / "kernel.mu").write_text(mu)
print("Generated sB4/16x192/s6 variants")
