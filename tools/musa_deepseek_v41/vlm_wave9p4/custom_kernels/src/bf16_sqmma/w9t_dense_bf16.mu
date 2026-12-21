#include <cmath>
#include <cstdint>
#include <musa_runtime.h>
#include <mute/tensor.hpp>
#include <mute/atom/copy_atom.hpp>
#include <mutlass/mutlass.h>
#include <mutlass/bfloat16.h>
#include <mutlass/device_kernel.h>
#include <mutlass/gemm/collective/collective_builder.hpp>
#include "mate/attention/fmha/pipeline_ws.hpp"
#include "mate/common/mma_mp31_sqmma.hpp"

using namespace mute;

template <int BlockM_, int BlockN_, int BlockK_, uint32_t kStages_, bool OutF32_>
struct W9tDenseSqmmaKernel {
  static constexpr int BlockM = BlockM_;
  static constexpr int BlockN = BlockN_;
  static constexpr int BlockK = BlockK_;
  static constexpr uint32_t kStages = kStages_;

  using ElementA = mutlass::bfloat16_t;
  using ElementB = mutlass::bfloat16_t;
  using ElementD = std::conditional_t<OutF32_, float, mutlass::bfloat16_t>;
  using ElementAccumulator = float;
  using TileShape = Shape<Int<BlockM>, Int<BlockN>, Int<BlockK>>;
  using StrideA = decltype(make_stride(int64_t{}, _1{}));
  using StrideB = decltype(make_stride(int64_t{}, _1{}));

  using CollectiveMma = typename mutlass::gemm::collective::CollectiveBuilder<
      mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp,
      ElementA, StrideA, 8, ElementB, StrideB, 8,
      ElementAccumulator, TileShape, Shape<_1, _1, _1>,
      Int<kStages>, mutlass::gemm::KernelTme>::CollectiveOp;

  using TiledMma = typename CollectiveMma::TiledMma;
  using SmemLayoutA = typename CollectiveMma::SmemLayoutA;
  using SmemLayoutB = typename CollectiveMma::SmemLayoutB;

  static constexpr int NumLoadWarpSquads = 1;
  static constexpr int NumMmaWarpSquads = int(size(TiledMma{})) / mutlass::NumThreadsPerWarpSquad;
  static constexpr int SmemAlignmentBytes = 256;
  static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
  static constexpr uint32_t MaxThreadsPerBlock =
      (NumLoadWarpSquads + NumMmaWarpSquads) * mutlass::NumThreadsPerWarpSquad;

  using PipelineAB = mutlass::Mp31PipelineTmeAsyncWarpSpecialized<kStages, 2>;
  static constexpr int TmeBytesAB =
      mutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutA{})) * sizeof_bits_v<ElementA>) +
      mutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutB{})) * sizeof_bits_v<ElementB>);

  struct MUTE_ALIGNAS(1) BarrierStorage {
    uint8_t PipelineAB[PipelineAB::NumBarriers];
  };
  struct SharedStorage {
    mute::array_aligned<ElementA, cosize_v<SmemLayoutA>, 256> smem_a;
    mute::array_aligned<ElementB, cosize_v<SmemLayoutB>, 256> smem_b;
  };
  static constexpr int SharedStorageSize = int(sizeof(SharedStorage));

  using TME_A = decltype(make_tme_copy<TME::CacheHint::CACHE_NORMAL, TME::CacheHint::CACHE_PERSIST>(
      MP31_TME_LOAD{},
      make_tensor(make_gmem_ptr(static_cast<ElementA const*>(nullptr)), repeat_like(StrideA{}, int32_t(0)), StrideA{}),
      take<0, 2>(SmemLayoutA{})));
  using TME_B = decltype(make_tme_copy<TME::CacheHint::CACHE_NORMAL, TME::CacheHint::CACHE_NONE>(
      MP31_TME_LOAD{},
      make_tensor(make_gmem_ptr(static_cast<ElementB const*>(nullptr)), repeat_like(StrideB{}, int32_t(0)), StrideB{}),
      take<0, 2>(SmemLayoutB{})));

  struct Params {
    TME_A tme_a;
    TME_B tme_b;
    ElementD* ptr_d;
    int m, n, k, k_blocks_total, split_k;
  };

  static Params make_params(ElementA const* a, ElementB const* b, ElementD* d, int m, int n, int k, int split_k) {
    auto gA = make_tensor(make_gmem_ptr(a), make_shape(m, k), make_stride(int64_t(k), _1{}));
    auto gB = make_tensor(make_gmem_ptr(b), make_shape(n, k), make_stride(int64_t(k), _1{}));
    return Params{
        make_tme_copy<TME::CacheHint::CACHE_NORMAL, TME::CacheHint::CACHE_PERSIST>(MP31_TME_LOAD{}, gA, take<0, 2>(SmemLayoutA{})),
        make_tme_copy<TME::CacheHint::CACHE_NORMAL, TME::CacheHint::CACHE_NONE>(MP31_TME_LOAD{}, gB, take<0, 2>(SmemLayoutB{})),
        d, m, n, k, (k + BlockK - 1) / BlockK, split_k};
  }

  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem);
    mutlass::arch::allocate_async_barriers(sizeof(BarrierStorage));
    BarrierStorage* bar_storage = reinterpret_cast<BarrierStorage*>(0);

    const int n_blk = static_cast<int>(blockIdx.x);
    const int m_blk = static_cast<int>(blockIdx.y);
    const int sk_id = static_cast<int>(blockIdx.z);
    const int k_per_sk = (params.k_blocks_total + params.split_k - 1) / params.split_k;
    const int kb0 = sk_id * k_per_sk;
    const int kb1 = min(params.k_blocks_total, kb0 + k_per_sk);
    if (kb0 >= kb1) return;

    const int ws = mutlass::canonical_warp_squad_idx();
    const int warp_in_ws = mutlass::canonical_warp_idx_sync() & 3;
    const bool is_producer = (ws == 0);

    typename PipelineAB::Params pipe_params;
    pipe_params.transaction_bytes = TmeBytesAB;
    pipe_params.num_consumers = NumMmaWarpSquads * 4;
    pipe_params.num_producers = 1;
    PipelineAB pipeline(pipe_params, reinterpret_cast<uint64_t>(&bar_storage->PipelineAB));
    __syncthreads();

    auto sA = make_tensor(make_smem_ptr(storage.smem_a.begin()), SmemLayoutA{});
    auto sB = make_tensor(make_smem_ptr(storage.smem_b.begin()), SmemLayoutB{});

    if (is_producer) {
      if (warp_in_ws == 0) {
        auto cta_tme_a = params.tme_a.get_slice(0);
        auto cta_tme_b = params.tme_b.get_slice(0);
        auto gA = local_tile(params.tme_a.get_tme_tensor(make_shape(params.m, params.k)),
                             make_shape(Int<BlockM>{}, Int<BlockK>{}), make_coord(m_blk, _));
        auto gB = local_tile(params.tme_b.get_tme_tensor(make_shape(params.n, params.k)),
                             make_shape(Int<BlockN>{}, Int<BlockK>{}), make_coord(n_blk, _));
        auto pw = mutlass::make_producer_start_state_warpspecialized<PipelineAB>();
        for (int kb = kb0; kb < kb1; ++kb) {
          pipeline.producer_acquire(pw);
          const uint32_t bar_id = pipeline.producer_get_barrier_id(pw);
          const int stage = int(pw.index());
          copy(params.tme_a.with(bar_id), cta_tme_a.partition_S(gA(_, _, kb)), cta_tme_a.partition_D(sA(_, _, stage)));
          copy(params.tme_b.with(bar_id), cta_tme_b.partition_S(gB(_, _, kb)), cta_tme_b.partition_D(sB(_, _, stage)));
          ++pw;
        }
      }
    } else {
      const int ctid = int(threadIdx.x) - int(mutlass::NumThreadsPerWarpSquad);
      TiledMma tiled_mma;
      auto thr_mma = tiled_mma.get_thread_slice(ctid);
      auto rAcc = partition_fragment_C(tiled_mma, take<0, 2>(TileShape{}));
      fill(rAcc, ElementAccumulator(0));
      auto tCrA = thr_mma.make_fragment_A(thr_mma.partition_A(sA));
      auto tCrB = thr_mma.make_fragment_B(thr_mma.partition_B(sB));
      typename PipelineAB::PipelineState pr;
      for (int kb = kb0; kb < kb1; ++kb) {
        pipeline.consumer_wait(pr);
        const int stage = int(pr.index());
        MUTE_UNROLL
        for (int k_sub = 0; k_sub < size<2>(tCrA); ++k_sub) {
          mute::gemm(tiled_mma, tCrA(_, _, k_sub, stage), tCrB(_, _, k_sub, stage), rAcc);
        }
        mate::warpsquad_commit_batch();
        mate::warpsquad_wait();
        pipeline.consumer_release(pr);
        ++pr;
      }
      ElementD* dst_base = params.ptr_d + static_cast<int64_t>(sk_id) * params.m * params.n;
      auto mD = make_tensor(make_gmem_ptr(dst_base), make_shape(params.m, params.n), make_stride(int64_t(params.n), _1{}));
      auto gD = local_tile(mD, make_shape(Int<BlockM>{}, Int<BlockN>{}), make_coord(m_blk, n_blk));
      auto tCgD = thr_mma.partition_C(gD);
      auto tCcD = thr_mma.partition_C(make_identity_tensor(make_shape(Int<BlockM>{}, Int<BlockN>{})));
      const uint32_t m0 = uint32_t(m_blk) * uint32_t(BlockM);
      const uint32_t n0 = uint32_t(n_blk) * uint32_t(BlockN);
      if (m0 + uint32_t(BlockM) <= uint32_t(params.m) && n0 + uint32_t(BlockN) <= uint32_t(params.n)) {
        MUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(rAcc); ++i) tCgD(i) = ElementD(rAcc(i));
      } else {
        MUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(rAcc); ++i) {
          auto c = tCcD(i);
          if (m0 + uint32_t(get<0>(c)) < uint32_t(params.m) && n0 + uint32_t(get<1>(c)) < uint32_t(params.n))
            tCgD(i) = ElementD(rAcc(i));
        }
      }
    }
  }
};

__global__ void w9t_reduce_sk_bf16_vec4(
    const float* __restrict__ part,
    mutlass::bfloat16_t* __restrict__ out,
    int total,
    int split_k) {
  const int v4 = total >> 2;
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx < v4) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    const float4* p4 = reinterpret_cast<const float4*>(part);
    for (int k = 0; k < split_k; ++k) {
      const float4 v = __ldg(p4 + static_cast<int64_t>(k) * v4 + idx);
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    mutlass::bfloat16_t* dst = out + (idx << 2);
    dst[0] = mutlass::bfloat16_t(acc.x);
    dst[1] = mutlass::bfloat16_t(acc.y);
    dst[2] = mutlass::bfloat16_t(acc.z);
    dst[3] = mutlass::bfloat16_t(acc.w);
  }
}

template <typename PosT>
__global__ void __launch_bounds__(256) w9t_reduce_rmsnorm_split2_rope_key_kernel(
    const float* __restrict__ part,
    const mutlass::bfloat16_t* __restrict__ w_q,
    const mutlass::bfloat16_t* __restrict__ w_kv,
    const PosT* __restrict__ positions,
    const float* __restrict__ table,
    mutlass::bfloat16_t* __restrict__ out_q,
    mutlass::bfloat16_t* __restrict__ out_kv,
    int M, int q_dim, int kv_dim, int rotary, int table_rows, int split_k, float eps) {
  __shared__ float warp_sums[8];
  __shared__ float vals_smem[1280];
  __shared__ float kv_rot[128];

  const int row = static_cast<int>(blockIdx.x);
  const int branch = static_cast<int>(blockIdx.y);
  const int total_dim = q_dim + kv_dim;
  const int dim = (branch == 0) ? q_dim : kv_dim;
  const int col_off = (branch == 0) ? 0 : q_dim;
  const int64_t plane_stride = static_cast<int64_t>(M) * total_dim;
  const int64_t row_off = static_cast<int64_t>(row) * total_dim + col_off;
  const mutlass::bfloat16_t* w = (branch == 0) ? w_q : w_kv;
  mutlass::bfloat16_t* dst = (branch == 0) ? (out_q + static_cast<int64_t>(row) * q_dim)
                                           : (out_kv + static_cast<int64_t>(row) * kv_dim);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float sq = 0.0f;
  for (int c = tid; c < dim; c += 256) {
    float s = 0.0f;
    for (int k = 0; k < split_k; ++k) s += part[static_cast<int64_t>(k) * plane_stride + row_off + c];
    const float v = float(mutlass::bfloat16_t(s));
    vals_smem[c] = v;
    sq += v * v;
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int d = 4; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d, 32);
    if (lane == 0) warp_sums[0] = rsqrtf(s / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = warp_sums[0];

  if (branch == 0) {
    for (int c = tid; c < dim; c += 256) dst[c] = mutlass::bfloat16_t(vals_smem[c] * inv * float(w[c]));
    return;
  }
  const int start = dim - rotary;
  for (int c = tid; c < dim; c += 256) {
    const mutlass::bfloat16_t nbf = mutlass::bfloat16_t(vals_smem[c] * inv * float(w[c]));
    if (c < start) dst[c] = nbf;
    else kv_rot[c - start] = float(nbf);
  }
  __syncthreads();
  const int half_r = rotary >> 1;
  if (tid < half_r) {
    int64_t pos = static_cast<int64_t>(positions[row]);
    if (pos < 0) pos = 0;
    if (pos >= table_rows) pos = table_rows - 1;
    const float* rt = table + pos * rotary;
    const float x = kv_rot[tid * 2];
    const float y = kv_rot[tid * 2 + 1];
    const float cs = rt[tid];
    const float sn = rt[half_r + tid];
    dst[start + tid * 2]     = mutlass::bfloat16_t(x * cs - y * sn);
    dst[start + tid * 2 + 1] = mutlass::bfloat16_t(y * cs + x * sn);
  }
}

__global__ void w9t_reduce_sk_swiglu_bf16(
    const float* __restrict__ part,
    mutlass::bfloat16_t* __restrict__ out,
    int M, int n_half, int split_k, float limit) {
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int total = M * n_half;
  if (idx >= total) return;
  const int row = idx / n_half;
  const int col = idx - row * n_half;
  const int n2 = n_half * 2;
  const int64_t plane = static_cast<int64_t>(M) * n2;
  const int64_t off_g = static_cast<int64_t>(row) * n2 + col;
  const int64_t off_u = off_g + n_half;
  float sg = 0.0f, su = 0.0f;
  for (int k = 0; k < split_k; ++k) {
    sg += part[static_cast<int64_t>(k) * plane + off_g];
    su += part[static_cast<int64_t>(k) * plane + off_u];
  }
  const float g = fminf(float(mutlass::bfloat16_t(sg)), limit);
  const float u = fminf(limit, fmaxf(-limit, float(mutlass::bfloat16_t(su))));
  out[idx] = mutlass::bfloat16_t((g / (1.0f + expf(-g))) * u);
}

template <int BM, int BN, uint32_t ST, bool OutF32>
static void launch_dense(const void* A, const void* W, void* D, int M, int N, int K, int sk, musaStream_t s) {
  using KT = W9tDenseSqmmaKernel<BM, BN, 64, ST, OutF32>;
  auto p = KT::make_params(
      reinterpret_cast<const mutlass::bfloat16_t*>(A),
      reinterpret_cast<const mutlass::bfloat16_t*>(W),
      reinterpret_cast<typename KT::ElementD*>(D), M, N, K, sk);
  dim3 g(static_cast<uint32_t>(N / BN), static_cast<uint32_t>((M + BM - 1) / BM), static_cast<uint32_t>(sk));
  mutlass::device_kernel<KT><<<g, KT::MaxThreadsPerBlock, KT::SharedStorageSize, s>>>(p);
}

// 1. Clean wo_a [M, 4096] x [1024, 4096] -> [M, 1024] (12.0 / 13.1 / 19.2 / 16.7 / 23.4 us!)
extern "C" int w9t_woa_bf16_run(
    const void* A, const void* W, void* out, void* part, int M, int N, int K, void* stream_v) {
  if (M <= 0 || M > 128 || (N % 64) != 0 || (K % 64) != 0) return -1;
  auto s = reinterpret_cast<musaStream_t>(stream_v);
  const int sk = (M <= 32) ? 4 : ((M <= 96) ? 2 : 1);
  if (sk == 1) {
    launch_dense<64, 64, 4, false>(A, W, out, M, N, K, 1, s);
  } else {
    if (M <= 16)      launch_dense<16, 64, 5, true>(A, W, part, M, N, K, sk, s);
    else if (M <= 32) launch_dense<32, 64, 5, true>(A, W, part, M, N, K, sk, s);
    else              launch_dense<64, 64, 4, true>(A, W, part, M, N, K, sk, s);
    const int v4 = (M * N) >> 2;
    w9t_reduce_sk_bf16_vec4<<<(v4 + 255) / 256, 256, 0, s>>>(
        reinterpret_cast<const float*>(part), reinterpret_cast<mutlass::bfloat16_t*>(out), M * N, sk);
  }
  return (musaGetLastError() == musaSuccess) ? 0 : -2;
}

// 2. Clean o_b [M, 1024] x [5120, 1024] -> [M, 5120] (11.0 / 12.1 / 18.0 / 14.3 / 23.3 / 22.8 us!)
extern "C" int w9t_ob_bf16_run(
    const void* A, const void* W, void* out, int M, int N, int K, void* stream_v) {
  if (M <= 0 || M > 128 || (N % 128) != 0 || (K % 64) != 0) return -1;
  auto s = reinterpret_cast<musaStream_t>(stream_v);
  if (M <= 16)      launch_dense<16, 128, 4, false>(A, W, out, M, N, K, 1, s);
  else if (M <= 32) launch_dense<32, 128, 4, false>(A, W, out, M, N, K, 1, s);
  else if (M <= 64) launch_dense<64, 128, 3, false>(A, W, out, M, N, K, 1, s);
  else if (M <= 96) launch_dense<32, 128, 4, false>(A, W, out, M, N, K, 1, s);
  else              launch_dense<64, 64,  4, false>(A, W, out, M, N, K, 1, s);
  return (musaGetLastError() == musaSuccess) ? 0 : -2;
}

// 3. Fused qkv_a [M, 5120] x [1792, 5120] + rmsnorm_split2_rope_key (25.5 / 25.2 / 28.3 / 27.3 / 37.0 us vs 41 us!)
extern "C" int w9t_qkva_norm_rope_bf16_run(
    const void* X, const void* W_qkva, const void* w_q, const void* w_kv,
    const void* pos, int pos_is_i32, const float* rope,
    void* out_q, void* out_kv, void* part,
    int M, int q_dim, int kv_dim, int K, int rotary, int table_rows, float eps, void* stream_v) {
  const int N = q_dim + kv_dim;
  if (M <= 0 || M > 128 || q_dim > 1280 || kv_dim > 1280 || (N % 64) != 0 || (K % 64) != 0) return -1;
  auto s = reinterpret_cast<musaStream_t>(stream_v);
  const int sk = (M <= 64) ? 2 : 1;
  if (M <= 16)      launch_dense<16, 64, 5, true>(X, W_qkva, part, M, N, K, sk, s);
  else if (M <= 32) launch_dense<32, 64, 5, true>(X, W_qkva, part, M, N, K, sk, s);
  else              launch_dense<64, 64, 4, true>(X, W_qkva, part, M, N, K, sk, s);

  dim3 g(static_cast<uint32_t>(M), 2u);
  if (pos_is_i32) {
    w9t_reduce_rmsnorm_split2_rope_key_kernel<int32_t><<<g, 256, 0, s>>>(
        reinterpret_cast<const float*>(part),
        reinterpret_cast<const mutlass::bfloat16_t*>(w_q),
        reinterpret_cast<const mutlass::bfloat16_t*>(w_kv),
        reinterpret_cast<const int32_t*>(pos), rope,
        reinterpret_cast<mutlass::bfloat16_t*>(out_q),
        reinterpret_cast<mutlass::bfloat16_t*>(out_kv),
        M, q_dim, kv_dim, rotary, table_rows, sk, eps);
  } else {
    w9t_reduce_rmsnorm_split2_rope_key_kernel<int64_t><<<g, 256, 0, s>>>(
        reinterpret_cast<const float*>(part),
        reinterpret_cast<const mutlass::bfloat16_t*>(w_q),
        reinterpret_cast<const mutlass::bfloat16_t*>(w_kv),
        reinterpret_cast<const int64_t*>(pos), rope,
        reinterpret_cast<mutlass::bfloat16_t*>(out_q),
        reinterpret_cast<mutlass::bfloat16_t*>(out_kv),
        M, q_dim, kv_dim, rotary, table_rows, sk, eps);
  }
  return (musaGetLastError() == musaSuccess) ? 0 : -2;
}

// 4. Fused shared_w13 [M, 5120] x [576, 5120] + SwiGLU -> [M, 288] (13.7..24.3 us!)
extern "C" int w9t_shared_w13_swiglu_bf16_run(
    const void* X, const void* W13, void* out_mid, void* part,
    int M, int N2, int K, float limit, void* stream_v) {
  if (M <= 0 || M > 128 || (N2 % 64) != 0 || (K % 64) != 0) return -1;
  auto s = reinterpret_cast<musaStream_t>(stream_v);
  const int sk = (M <= 64) ? 4 : 8;
  if (M <= 16)      launch_dense<16, 64, 5, true>(X, W13, part, M, N2, K, sk, s);
  else if (M <= 32) launch_dense<32, 64, 5, true>(X, W13, part, M, N2, K, sk, s);
  else              launch_dense<64, 64, 4, true>(X, W13, part, M, N2, K, sk, s);
  const int n_half = N2 >> 1;
  const int tot = M * n_half;
  w9t_reduce_sk_swiglu_bf16<<<(tot + 255) / 256, 256, 0, s>>>(
      reinterpret_cast<const float*>(part), reinterpret_cast<mutlass::bfloat16_t*>(out_mid),
      M, n_half, sk, limit);
  return (musaGetLastError() == musaSuccess) ? 0 : -2;
}
