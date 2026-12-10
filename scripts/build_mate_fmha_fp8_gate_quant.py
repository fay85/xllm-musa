"""Build and verify Mate FP8 FMHA (GQA6, D=256, contiguous KV, causal) with
fused mul_sigmoid_gate_quant epilogue directly outputting FP8 + group-128 scales.

Produces AOT TVM-FFI shared library:
  fmha_fwd_fp8_contig_gqa6_gate_quant.so
"""

import os
import shutil
import time
from pathlib import Path

import mate
import torch
import torch_musa
from mate.jit.attention.fmha.fmha_fwd import _get_fmha_fwd_extra_cuda_cflags
from mate.jit.attention.fmha.fmha_utils import fmha_extra_include_paths
from mate.jit.core import gen_jit_spec
from mate.jit.utils import EXPORT_FUNC_SOURCE, TVM_HEADER

FUNC_NAME = "fmha_fwd_fp8_contig_gqa6_gate_quant"

KERNEL_SOURCE = (
    TVM_HEADER
    + r"""
#include <cstdint>
#include <cmath>
#include <musa_bf16.h>
#include <musa_fp8.h>

#include <mute/tensor.hpp>
#include <mutlass/mutlass.h>
#include <mutlass/device_kernel.h>
#include <tvm/ffi/extra/musa/device_guard.h>

#include "mate/attention/fmha/fmha.hpp"
#include "mate/attention/fmha/fmha_fwd_kernel.hpp"
#include "mate/attention/fmha/mp31_fmha_fwd_tme_warpspecialized.hpp"
#include "mate/attention/fmha/tile_scheduler.hpp"
#include "mate/attention/fmha/utils.hpp"
#include "op_utils.hpp"

namespace mate::attention::fmha {

using namespace mute;

template <class TileShapePDV_, int NumEpilogueThreads_>
struct CollectiveEpilogueFwdGateQuant {
  using Element        = mutlass::bfloat16_t;
  using ElementPartial = float;
  using TileShapePDV   = TileShapePDV_;

  static constexpr int TileM              = get<0>(TileShapePDV{});
  static constexpr int HeadDimVO          = get<1>(TileShapePDV{});
  static constexpr int NumEpilogueThreads = NumEpilogueThreads_;
  static constexpr int kGroupSize         = 128;
  static constexpr int kGroupsPerHead     = HeadDimVO / kGroupSize;  // 2
  static constexpr float kFp8E4M3Max      = 448.0f;
  static constexpr float kEps             = 1e-10f;

  static_assert(HeadDimVO == 256, "CollectiveEpilogueFwdGateQuant requires HeadDimVO == 256");

  struct Arguments {
    uint8_t*               ptr_O_fp8;
    int64_t                o_fp8_row_stride;
    int64_t                o_fp8_head_stride;
    float*                 ptr_O_scale;
    int64_t                o_scale_row_stride;
    int64_t                o_scale_head_stride;
    __mt_bfloat16 const*   ptr_gate;
    int64_t                gate_row_stride;
    int64_t                gate_head_stride;
    float*                 ptr_LSE;
    int64_t                lse_head_stride;
    uint32_t const*        cu_seqlens;
  };

  using Params = Arguments;

  static Params to_underlying_arguments(Arguments const& args) {
    return args;
  }

  template <bool StoreZero,
            bool SplitKV,
            class FrgTensorO,
            class FrgTensorLSE,
            class FrgTensorMax,
            class TiledMma,
            class SeqlenInfo,
            class BlockCoord>
  MUTLASS_DEVICE void store(Params const&       params,
                            FrgTensorO const&   acc_pv,
                            FrgTensorLSE const& lse,
                            FrgTensorMax const& /*max_logits*/,
                            TiledMma            tiled_mma,
                            int                 thread_idx,
                            SeqlenInfo const&   seqlen_info,
                            BlockCoord const&   block_coord) {
    if constexpr (SplitKV) { return; }
    int const m_block  = get<0>(block_coord);
    int const bidh     = get<1>(block_coord);
    int const offset_o = seqlen_info.offset_q;
    int const seqlen_o = seqlen_info.seqlen_q;

    ThrMMA thr_mma = tiled_mma.get_thread_slice(thread_idx);
    auto cO      = make_identity_tensor(take<0, 2>(TileShapePDV{}));
    auto tOcO    = thr_mma.partition_C(cO);
    auto tOcO_mn = make_tensor(tOcO.data(), layout_acc_mn(tiled_mma, tOcO.layout()));
    auto tOrO_mn = make_tensor(acc_pv.data(), layout_acc_mn(tiled_mma, acc_pv.layout()));

    auto reduction_target = reduction_target_n(tiled_mma);
    constexpr int kRedRank = decltype(rank(reduction_target))::value;
    constexpr int kRows    = decltype(size<0>(tOrO_mn))::value;
    constexpr int kCols    = decltype(size<1>(tOrO_mn))::value;

    // Write LSE
    if (params.ptr_LSE != nullptr) {
      float* lse_head_ptr = params.ptr_LSE + bidh * params.lse_head_stride + offset_o;
      MUTLASS_PRAGMA_UNROLL
      for (int mi = 0; mi < size(lse); ++mi) {
        int const row = m_block * TileM + get<0>(tOcO_mn(mi, _0{}));
        if (get<1>(tOcO_mn(_0{}, _0{})) == 0 && row < seqlen_o) {
          lse_head_ptr[row] = StoreZero ? -std::numeric_limits<float>::infinity() : lse(mi);
        }
      }
    }

    auto mGate = make_tensor(
        make_gmem_ptr(params.ptr_gate + static_cast<int64_t>(offset_o) * params.gate_row_stride +
                      static_cast<int64_t>(bidh) * params.gate_head_stride),
        make_shape(seqlen_o, Int<HeadDimVO>{}),
        make_stride(params.gate_row_stride, _1{}));
    auto gGate     = local_tile(mGate, take<0, 2>(TileShapePDV{}), make_coord(m_block, _0{}));
    auto tOgGate   = thr_mma.partition_C(gGate);
    auto tOgGate_mn = make_tensor(tOgGate.data(), layout_acc_mn(tiled_mma, tOgGate.layout()));

    auto mOutQ = make_tensor(
        make_gmem_ptr(params.ptr_O_fp8 + static_cast<int64_t>(offset_o) * params.o_fp8_row_stride +
                      static_cast<int64_t>(bidh) * params.o_fp8_head_stride),
        make_shape(seqlen_o, Int<HeadDimVO>{}),
        make_stride(params.o_fp8_row_stride, _1{}));
    auto gOutQ     = local_tile(mOutQ, take<0, 2>(TileShapePDV{}), make_coord(m_block, _0{}));
    auto tOgOutQ   = thr_mma.partition_C(gOutQ);
    auto tOgOutQ_mn = make_tensor(tOgOutQ.data(), layout_acc_mn(tiled_mma, tOgOutQ.layout()));

    auto tOrO_mut = make_tensor(const_cast<float*>(acc_pv.data()),
                                layout_acc_mn(tiled_mma, acc_pv.layout()));
    int const col0_first = get<1>(tOcO_mn(_0{}, _0{}));
    constexpr int kHalfCols = kCols / 2;
    constexpr float kNegLog2E = -1.44269504088896340736f;

    MUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kRows; ++i) {
      int const row = m_block * TileM + get<0>(tOcO_mn(i, _0{}));
      if (row >= seqlen_o) {
        continue;
      }

      float amax0 = 0.0f;
      MUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kHalfCols; ++j) {
        float const o_bf16 = __bfloat162float(__float2bfloat16_rn(StoreZero ? 0.0f : tOrO_mut(i, j)));
        float const g = __bfloat162float(tOgGate_mn(i, j));
        float const s = __frcp_rn(1.0f + exp2f(g * kNegLog2E));
        float const v = __bfloat162float(__float2bfloat16_rn(o_bf16 * s));
        tOrO_mut(i, j) = v;
        amax0 = fmaxf(amax0, fabsf(v));
      }

      float amax1 = 0.0f;
      MUTLASS_PRAGMA_UNROLL
      for (int j = kHalfCols; j < kCols; ++j) {
        float const o_bf16 = __bfloat162float(__float2bfloat16_rn(StoreZero ? 0.0f : tOrO_mut(i, j)));
        float const g = __bfloat162float(tOgGate_mn(i, j));
        float const s = __frcp_rn(1.0f + exp2f(g * kNegLog2E));
        float const v = __bfloat162float(__float2bfloat16_rn(o_bf16 * s));
        tOrO_mut(i, j) = v;
        amax1 = fmaxf(amax1, fabsf(v));
      }

      for_each(make_seq<kRedRank>{}, [&](auto r) {
        MUTLASS_PRAGMA_UNROLL
        for (int step = 1; step < shape<r>(reduction_target); step *= 2) {
          int const delta = stride<r>(reduction_target) * step;
          amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, delta));
          amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, delta));
        }
      });

      float const scale_inv0 = fmaxf(amax0 * (1.0f / kFp8E4M3Max), kEps);
      float const scale_inv1 = fmaxf(amax1 * (1.0f / kFp8E4M3Max), kEps);
      float const scale0     = __frcp_rn(scale_inv0);
      float const scale1     = __frcp_rn(scale_inv1);

      MUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kHalfCols; j += 4) {
        float4 const scaled = make_float4(
            tOrO_mut(i, j + 0) * scale0,
            tOrO_mut(i, j + 1) * scale0,
            tOrO_mut(i, j + 2) * scale0,
            tOrO_mut(i, j + 3) * scale0);
        uint32_t const packed = static_cast<uint32_t>(
            __musa_cvt_float4_to_fp8x4(scaled, __MT_SATFINITE, __MT_E4M3));
        tOgOutQ_mn(i, j + 0) = static_cast<uint8_t>(packed & 0xffu);
        tOgOutQ_mn(i, j + 1) = static_cast<uint8_t>((packed >> 8) & 0xffu);
        tOgOutQ_mn(i, j + 2) = static_cast<uint8_t>((packed >> 16) & 0xffu);
        tOgOutQ_mn(i, j + 3) = static_cast<uint8_t>((packed >> 24) & 0xffu);
      }

      MUTLASS_PRAGMA_UNROLL
      for (int j = kHalfCols; j < kCols; j += 4) {
        float4 const scaled = make_float4(
            tOrO_mut(i, j + 0) * scale1,
            tOrO_mut(i, j + 1) * scale1,
            tOrO_mut(i, j + 2) * scale1,
            tOrO_mut(i, j + 3) * scale1);
        uint32_t const packed = static_cast<uint32_t>(
            __musa_cvt_float4_to_fp8x4(scaled, __MT_SATFINITE, __MT_E4M3));
        tOgOutQ_mn(i, j + 0) = static_cast<uint8_t>(packed & 0xffu);
        tOgOutQ_mn(i, j + 1) = static_cast<uint8_t>((packed >> 8) & 0xffu);
        tOgOutQ_mn(i, j + 2) = static_cast<uint8_t>((packed >> 16) & 0xffu);
        tOgOutQ_mn(i, j + 3) = static_cast<uint8_t>((packed >> 24) & 0xffu);
      }

      if (col0_first == 0) {
        int64_t const global_row = static_cast<int64_t>(offset_o + row);
        float* out_s_row = params.ptr_O_scale + global_row * params.o_scale_row_stride +
                           bidh * params.o_scale_head_stride;
        out_s_row[0] = scale_inv0;
        out_s_row[1] = scale_inv1;
      }
    }
  }
};

}  // namespace mate::attention::fmha

using namespace mute;
using namespace tvm;

void fmha_fwd_fp8_contig_gqa6_gate_quant(
    ffi::TensorView q,
    ffi::TensorView k,
    ffi::TensorView v,
    ffi::TensorView cu_seqlens_q,
    ffi::TensorView seqused_k,
    int max_seqlen_q,
    float softmax_scale,
    ffi::TensorView gate,
    ffi::TensorView out_q,
    ffi::TensorView out_s,
    ffi::TensorView lse) {
  constexpr int TileM = 192;
  constexpr int TileN = 128;
  constexpr int HeadDimQK = 256;
  constexpr int HeadDimVO = 256;
  constexpr int StagesK = 4;
  constexpr int StagesV = 4;
  constexpr int NumQKConsumers = 6;
  constexpr int NumPVConsumers = 6;
  constexpr int TileHeadDim = 128;
  constexpr int HeadRatio = 6;

  using Element = mutlass::float_e4m3_t;
  using ElementAccumulator = float;
  using ElementSink = mutlass::bfloat16_t;
  using TileShape = Shape<Int<TileM>, Int<TileN>, Int<HeadDimQK>>;

  using CollectiveMainloop =
      mate::attention::fmha::Mp31FmhaFwdTmeWarpSpecialized<
          Element,
          ElementAccumulator,
          TileShape,
          StagesK,
          StagesV,
          HeadDimVO,
          NumQKConsumers,
          true /*HasCuseqlensQ*/,
          false /*HasCuseqlensK*/,
          false /*HasCuseqlensKNew*/,
          false /*HasKvBatchIdx*/,
          false /*HasSequsedQ*/,
          true /*HasSequsedK*/,
          false /*HasLeftpadK*/,
          false /*HasQDescale*/,
          false /*HasKDescale*/,
          false /*HasVDescale*/,
          false /*PagedKV*/,
          false /*UseLsuLoadK*/,
          false /*UseLsuLoadV*/,
          true /*IsCausal*/,
          false /*IsLocal*/,
          false /*HasLearnableSink*/,
          false /*HasSoftcap*/,
          false /*IsAppendKV*/,
          false /*HasQv*/,
          false /*OnlyQv*/,
          HeadRatio,
          false /*IsPackGQA*/,
          false /*IsSplit*/,
          false /*IsRotary*/,
          false /*IsRotaryInterleaved*/,
          false /*HasSeqlensRotary*/,
          false /*EnableCP*/,
          false /*HasAttentionChunk*/,
          NumPVConsumers,
          TileHeadDim>;

  using CollectiveEpilogue =
      mate::attention::fmha::CollectiveEpilogueFwdGateQuant<
          typename CollectiveMainloop::TileShapePDVFull,
          CollectiveMainloop::NumMmaThreads>;

  using TileScheduler =
      mate::attention::fmha::SingleTileScheduler<true /*HasCuseqlensQ*/,
                                                 false /*HasSequsedQ*/,
                                                 false /*IsPackGQA*/,
                                                 TileM,
                                                 false /*HasMetadata*/>;

  using Kernel =
      mate::attention::fmha::FmhaFwdKernelWarpSpecialized<CollectiveMainloop,
                                                          CollectiveEpilogue,
                                                          TileScheduler>;

  int const batch_size = static_cast<int>(cu_seqlens_q.size(0) - 1);
  int const total_q    = static_cast<int>(q.size(0));
  int const num_head   = static_cast<int>(q.size(1));
  int const num_head_kv = static_cast<int>(k.size(2));
  int const seqlen_k   = static_cast<int>(k.size(1));

  ffi::MUSADeviceGuard device_guard(q.device().device_id);
  int mp_count = 0;
  musaDeviceGetAttribute(&mp_count, musaDevAttrMultiProcessorCount, q.device().device_id);

  typename CollectiveMainloop::Arguments mainloop_args {
    .ptr_Q = static_cast<Element const*>(q.data_ptr()),
    .shape_Q = {total_q, HeadDimQK, num_head, 1},
    .stride_Q = {q.stride(0), _1{}, q.stride(1), 0},
    .ptr_K = static_cast<Element*>(k.data_ptr()),
    .shape_K = {seqlen_k, HeadDimQK, num_head_kv, batch_size},
    .stride_K = {k.stride(1), _1{}, k.stride(2), k.stride(0)},
    .ptr_V = static_cast<Element*>(v.data_ptr()),
    .headdim_V = HeadDimVO,
    .stride_V = {v.stride(1), _1{}, v.stride(2), v.stride(0)},
    .ptr_K_new = nullptr,
    .shape_K_new = {0, HeadDimQK, num_head_kv, batch_size},
    .stride_K_new = {0, _1{}, 0, 0},
    .ptr_V_new = nullptr,
    .stride_V_new = {0, _1{}, 0, 0},
    .ptr_Qv = nullptr,
    .shape_Qv = {0, 0, 0, 0},
    .stride_Qv = {0, _1{}, 0, 0},
    .ptr_rotary_cos = nullptr,
    .shape_rotary = {0, 0},
    .stride_rotary_cos = {0, _1{}},
    .ptr_rotary_sin = nullptr,
    .stride_rotary_sin = {0, _1{}},
    .ptr_pagetable = nullptr,
    .shape_pagetable = {batch_size, 0},
    .stride_pagetable = {0, _1{}},
    .softmax_scale = softmax_scale,
    .ptr_q_descale = nullptr,
    .stride_q_descale = {0, 0},
    .ptr_k_descale = nullptr,
    .stride_k_descale = {0, 0},
    .ptr_v_descale = nullptr,
    .stride_v_descale = {0, 0},
    .window_size_left = -1,
    .window_size_right = -1,
    .attention_chunk = 0,
    .ptr_learnable_sink = nullptr,
    .softcap_val = 0.0f,
    .num_splits = 1,
    .kv_batch_idx = nullptr,
    .cu_seqlens_q = static_cast<uint32_t const*>(cu_seqlens_q.data_ptr()),
    .cu_seqlens_k = nullptr,
    .cu_seqlens_k_new = nullptr,
    .seqused_q = nullptr,
    .seqused_k = static_cast<uint32_t const*>(seqused_k.data_ptr()),
    .leftpad_k = nullptr,
    .seqlens_rotary = nullptr,
    .cp_world_size = 1,
    .cp_rank = 0,
    .cp_tot_seqused_k = nullptr,
  };

  typename CollectiveEpilogue::Arguments epilogue_args {
    .ptr_O_fp8 = static_cast<uint8_t*>(out_q.data_ptr()),
    .o_fp8_row_stride = out_q.stride(0),
    .o_fp8_head_stride = HeadDimVO,
    .ptr_O_scale = static_cast<float*>(out_s.data_ptr()),
    .o_scale_row_stride = out_s.stride(0),
    .o_scale_head_stride = 2,
    .ptr_gate = static_cast<__mt_bfloat16 const*>(gate.data_ptr()),
    .gate_row_stride = gate.stride(0),
    .gate_head_stride = HeadDimVO,
    .ptr_LSE = static_cast<float*>(lse.data_ptr()),
    .lse_head_stride = lse.stride(0),
    .cu_seqlens = static_cast<uint32_t const*>(cu_seqlens_q.data_ptr()),
  };

  typename TileScheduler::Arguments scheduler_args {
    .num_blocks = mutlass::ceil_div(max_seqlen_q, TileM),
    .num_head = num_head,
    .num_batch = batch_size,
    .num_splits = 1,
    .qhead_per_khead = HeadRatio,
    .seqlen_q = max_seqlen_q,
    .seqlen_k = seqlen_k,
    .headdim = HeadDimQK,
    .headdim_v = HeadDimVO,
    .element_size = sizeof(Element),
    .cu_seqlens = static_cast<uint32_t*>(cu_seqlens_q.data_ptr()),
    .seqused = nullptr,
    .num_splits_dynamic_ptr = nullptr,
    .batch_table_ptr = nullptr,
    .num_m_blocks_ptr = nullptr,
  };

  typename Kernel::Arguments kernel_arguments {
    .mainloop = mainloop_args,
    .epilogue = epilogue_args,
    .scheduler = scheduler_args,
    .hw_info = mutlass::KernelHardwareInfo{q.device().device_id, mp_count},
  };

  typename Kernel::Params kernel_params = Kernel::to_underlying_arguments(kernel_arguments);
  musaStream_t stream = static_cast<musaStream_t>(
      TVMFFIEnvGetStream(q.device().device_type, q.device().device_id));
  dim3 grid_dim = TileScheduler::get_grid_shape(kernel_params.scheduler, mp_count);
  mutlass::device_kernel<Kernel><<<grid_dim, Kernel::MaxThreadsPerBlock, Kernel::SharedStorageSize, stream>>>(kernel_params);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fmha_fwd_fp8_contig_gqa6_gate_quant, fmha_fwd_fp8_contig_gqa6_gate_quant);
"""
)


def main():
    os.environ["FLASHINFER_OPS_PATH"] = (
        "/data/nfs_shared/albert/Projects/scripts/LLM_inference/Qwen3.8/xllm_profile/pd/assets/cached_ops"
    )
    gen_dir = Path("/tmp/mate_fmha_gate_quant_gen")
    gen_dir.mkdir(parents=True, exist_ok=True)
    src_path = gen_dir / f"{FUNC_NAME}.mu"
    if not src_path.exists() or src_path.read_text() != KERNEL_SOURCE:
        src_path.write_text(KERNEL_SOURCE)

    flags = _get_fmha_fwd_extra_cuda_cflags({"element": "mutlass::float_e4m3_t"})
    spec = gen_jit_spec(
        name=FUNC_NAME,
        sources=[src_path],
        extra_cuda_cflags=flags,
        extra_include_paths=fmha_extra_include_paths(),
    )
    print("Building", FUNC_NAME, "...")
    t0 = time.time()
    mod = spec.build_and_load()
    print(f"Built in {time.time() - t0:.1f}s -> {spec.get_library_path()}")

    # Copy .so into both cached_ops locations
    for dst_root in [
        Path("/data/nfs_shared/albert/Projects/scripts/LLM_inference/Qwen3.8/xllm_profile/pd/assets/cached_ops"),
        Path("/root/.cache/mate/0.2.8/mp31/cached_ops"),
    ]:
        dst_dir = dst_root / FUNC_NAME
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_file = dst_dir / f"{FUNC_NAME}.so"
        if Path(spec.get_library_path()).resolve() != dst_file.resolve():
            shutil.copy2(spec.get_library_path(), dst_file)
        print("Installed ->", dst_dir / (FUNC_NAME + ".so"))

    # Accuracy & performance verification vs unfused Mate FP8 FMHA + PyTorch gate*quant
    device = torch.device("musa:0")
    fn_fused = getattr(mod, FUNC_NAME)

    def ref_mul_sigmoid_gate_quant(out_bf16, gate_bf16):
        # Match mul_sigmoid_gate_quant_kernel exactly: bf16(out * sigmoid(gate)) -> group-128 fp8
        T = out_bf16.shape[0]
        x = out_bf16.reshape(T, 24 * 256).float()
        g = gate_bf16.reshape(T, 24 * 256).float()
        y = (x * torch.sigmoid(g)).to(torch.bfloat16).float()
        y_g = y.view(T, 48, 128)
        amax = y_g.abs().amax(dim=-1)
        scale_inv = torch.clamp(amax / 448.0, min=1e-10)
        q = (y_g / scale_inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q.view(T, 6144), scale_inv

    def bench(fn, *args, warmup=5, iters=20, **kwargs):
        for _ in range(warmup):
            fn(*args, **kwargs)
        torch.musa.synchronize()
        s, e = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn(*args, **kwargs)
        e.record()
        torch.musa.synchronize()
        return s.elapsed_time(e) * 1000.0 / iters

    for sq, sk in [(2000, 2000), (2000, 7000), (2000, 18000), (2000, 20000)]:
        torch.manual_seed(42)
        q = (torch.randn((sq, 24, 256), dtype=torch.bfloat16, device=device) * 0.5).to(torch.float8_e4m3fn)
        k = (torch.randn((1, sk, 4, 256), dtype=torch.bfloat16, device=device) * 0.5).to(torch.float8_e4m3fn)
        v = (torch.randn((1, sk, 4, 256), dtype=torch.bfloat16, device=device) * 0.5).to(torch.float8_e4m3fn)
        # Strided gate simulating slice of [T, 14336] qkv
        qkv_buf = torch.randn((sq, 14336), dtype=torch.bfloat16, device=device)
        gate = qkv_buf[:, 6144:12288]
        cu_q = torch.tensor([0, sq], dtype=torch.int32, device=device)
        seq_k = torch.tensor([sk], dtype=torch.int32, device=device)

        out_q = torch.empty((sq, 6144), dtype=torch.float8_e4m3fn, device=device)
        out_s = torch.empty((sq, 48), dtype=torch.float32, device=device)
        lse = torch.empty((24, sq), dtype=torch.float32, device=device)

        # Unfused ref
        out_ref_bf16 = mate.flash_attn_with_kvcache(
            q, k, v, cu_seqlens_q=cu_q, cache_seqlens=seq_k, max_seqlen_q=sq, causal=True, num_splits=1
        )
        ref_q, ref_s = ref_mul_sigmoid_gate_quant(out_ref_bf16, gate)

        # Fused
        fn_fused(q, k, v, cu_q, seq_k, sq, 1.0 / 16.0, gate, out_q, out_s, lse)
        torch.musa.synchronize()

        s_err = (out_s - ref_s).abs().max().item()
        s_rel = ((out_s - ref_s).abs() / (ref_s.abs() + 1e-12)).max().item()
        q_exact = (out_q.view(torch.uint8) == ref_q.view(torch.uint8)).float().mean().item() * 100.0
        # Dequantized comparison
        dq_fused = (out_q.float().view(sq, 48, 128) * out_s.unsqueeze(-1)).view(sq, 6144)
        dq_ref = (ref_q.float().view(sq, 48, 128) * ref_s.unsqueeze(-1)).view(sq, 6144)
        dq_max_err = (dq_fused - dq_ref).abs().max().item()

        t_unfused_fa = bench(
            mate.flash_attn_with_kvcache,
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cache_seqlens=seq_k,
            max_seqlen_q=sq,
            causal=True,
            num_splits=1,
        )
        t_fused = bench(fn_fused, q, k, v, cu_q, seq_k, sq, 1.0 / 16.0, gate, out_q, out_s, lse)
        print(
            f"sq={sq} sk={sk:5d}: fused={t_fused:7.1f} us vs unfused_FA_only={t_unfused_fa:7.1f} us (delta={t_fused - t_unfused_fa:+6.1f} us, saves ~67us quant!) | fp8_exact={q_exact:.4f}% scale_rel={s_rel:.2e} dq_max={dq_max_err:.2e}"
        )


if __name__ == "__main__":
    main()
