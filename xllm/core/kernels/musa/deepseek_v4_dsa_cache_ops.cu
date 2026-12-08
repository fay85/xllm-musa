/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#if !defined(USE_MUSA)
#include <c10/cuda/CUDAStream.h>
#else
#ifndef CUDART_INF_F
#define CUDART_INF_F (__int_as_float(0x7f800000))
#endif
#endif
#include <c10/util/Float8_e4m3fn.h>
#include <cub/block/block_radix_sort.cuh>
#include <glog/logging.h>
#include <musa_runtime_api.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <unordered_map>

#include "core/kernels/musa/musa_dsv4_ops_api.h"
#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "core/util/env_var.h"
#ifndef MUSART_INF_FP16
#define MUSART_INF_FP16 __float2half_rn(INFINITY)
#endif
#ifndef MUSART_INF_BF16
#define MUSART_INF_BF16 __ushort_as_bfloat16(0x7F80)
#endif

namespace xllm::kernel::musa {

namespace {
__global__ void dsv4_greedy_verify_tokens_kernel(
    const int64_t* draft, const int64_t* target, int64_t* output, int32_t width) {
  const int32_t lane = threadIdx.x;
  const int64_t row = blockIdx.x;
  // Diagnostic alternative to the ballot implementation: one lane finds
  // the first mismatch and writes the accepted prefix (at most 31 drafts).
  // End-to-end A/B also changes target probability materialization when the
  // fast verifier is disabled, so it does not isolate a ballot/kernel defect.
  // Keep this candidate subject to identical-input eager/Graph unit tests.
  if (lane == 0) {
    int32_t first_rejected = width;
    for (int32_t i = 0; i < width; ++i) {
      if (draft[row * width + i] != target[row * (width + 1) + i]) {
        first_rejected = i;
        break;
      }
    }
    for (int32_t i = 0; i <= width; ++i) {
      const int64_t index = row * (width + 1) + i;
      output[index] = i <= first_rejected ? target[index] : int64_t{-1};
    }
  }
}
}  // namespace

torch::Tensor deepseek_v4_greedy_verify_tokens(
    const torch::Tensor& draft_tokens,
    const torch::Tensor& target_tokens,
    const torch::Tensor& output) {
  CHECK_EQ(draft_tokens.dim(), 2);
  CHECK_EQ(target_tokens.dim(), 2);
  CHECK_EQ(target_tokens.size(0), draft_tokens.size(0));
  CHECK_EQ(target_tokens.size(1), draft_tokens.size(1) + 1);
  CHECK_EQ(output.sizes(), target_tokens.sizes());
  CHECK_GT(draft_tokens.size(0), 0);
  CHECK_GT(draft_tokens.size(1), 0);
  CHECK_LT(draft_tokens.size(1), 32);
  for (const torch::Tensor& tensor : {draft_tokens, target_tokens, output}) {
    CHECK_EQ(tensor.scalar_type(), torch::kInt64);
    CHECK(tensor.is_contiguous());
    CHECK_EQ(tensor.device(), target_tokens.device());
  }
  const XLLMOptionalDeviceGuard guard(target_tokens.device());
  dsv4_greedy_verify_tokens_kernel<<<draft_tokens.size(0), 32, 0,
      current_musa_stream(target_tokens.device())>>>(
      draft_tokens.data_ptr<int64_t>(), target_tokens.data_ptr<int64_t>(),
      output.data_ptr<int64_t>(), static_cast<int32_t>(draft_tokens.size(1)));
  check_musa_kernel_launch("dsv4 greedy accepted prefix");
  return output;
}

// W8R_TREE_2B_VERIFY_IMPL_AUTO_POS
namespace {
template <typename PosT>
__global__ void dsv4_tree_2b_greedy_verify_kernel(
    const int64_t* __restrict__ draft,     // [B, K] (K=5 or K=7)
    const int64_t* __restrict__ target,    // [B, Q] (Q=K+1: 6 or 8)
    const PosT* __restrict__ positions,    // [B * Q] (first axis if 2D)
    int64_t* __restrict__ output,          // [B, Q]
    int64_t* __restrict__ branch_b_win,    // [B]
    uint8_t* __restrict__ embeddings,      // [B, Q, emb_row_bytes] or nullptr
    int64_t emb_row_bytes,
    int32_t K,
    int32_t Q,
    int32_t is_tree_2l = 0) {
  // W10E_TREE2L_VERIFY
  __shared__ int32_t s_bwin;
  __shared__ int32_t s_is_tree3b;
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t b_slot = Q - 2;       // 4 for Q=6, 6 for Q=8, 8 for Q=10
  const int32_t b_draft = K - 2;      // 3 for K=5, 5 for K=7
  if (tid == 0) {
    const int64_t* d = draft + r * K;
    const int64_t* t = target + r * Q;
    int64_t* o = output + r * Q;
    // Wave 10A: Unified 2-branch verify across Q in {6, 8, 10} (b_slot = Q-2, b_draft = K-2)
    const int64_t p0 = static_cast<int64_t>(positions[r * Q]);
    const int64_t pb = static_cast<int64_t>(positions[r * Q + b_slot]);
    const bool is_tree3b = false;
    const int32_t branch_depth =
        (Q == 6 || Q == 8 || Q == 10) ? ((pb == p0 + 1) ? 0 : ((pb == p0 + 2) ? 1 : -1)) : -1;
    int32_t bwin = 0;
    if (branch_depth == 2) {
      // Q=10 3-Branch Tree: A=[d0..d4], B(d=0)=[d5,d6] at slots 6,7, C(d=1)=[d7,d8] at slots 8,9
      const int64_t t0 = t[0];
      if (t0 != d[0]) {
        if (t0 == d[5]) {
          o[0] = t0;
          o[1] = t[6];
          if (t[6] == d[6]) {
            o[2] = t[7];
            bwin = 3;
          } else {
            o[2] = int64_t{-1};
            bwin = 2;
          }
          for (int32_t i = 3; i < Q; ++i) o[i] = int64_t{-1};
        } else {
          o[0] = t0;
          for (int32_t i = 1; i < Q; ++i) o[i] = int64_t{-1};
        }
      } else if (t[1] == d[1]) {
        int32_t first_rej = 5;
        for (int32_t i = 2; i < 5; ++i) {
          if (d[i] != t[i]) { first_rej = i; break; }
        }
        for (int32_t i = 0; i < Q; ++i) {
          o[i] = (i <= first_rej) ? t[i] : int64_t{-1};
        }
      } else if (t[1] == d[7]) {
        o[0] = t0;
        o[1] = t[1];
        o[2] = t[8];
        if (t[8] == d[8]) {
          o[3] = t[9];
          bwin = 14;
        } else {
          o[3] = int64_t{-1};
          bwin = 13;
        }
        for (int32_t i = 4; i < Q; ++i) o[i] = int64_t{-1};
      } else {
        o[0] = t0;
        o[1] = t[1];
        for (int32_t i = 2; i < Q; ++i) o[i] = int64_t{-1};
      }
    } else if (branch_depth < 0) {
      int32_t first_rej = K;
      for (int32_t i = 0; i < K; ++i) {
        if (d[i] != t[i]) { first_rej = i; break; }
      }
      for (int32_t i = 0; i < Q; ++i) {
        o[i] = (i <= first_rej) ? t[i] : int64_t{-1};
      }
    } else if (branch_depth == 0 && is_tree_2l != 0) {
      // Tree-2L: Leaf 0 = d[b_draft] at b_slot (parent=root), Leaf 1 = d[b_draft+1] at b_slot+1 (parent=a0)!
      const int64_t t0 = t[0];
      if (t0 != d[0]) {
        if (t0 == d[b_draft]) {
          o[0] = t0;
          o[1] = t[b_slot];
          bwin = 2;  // Leaf 0 wins: copy slot b_slot -> slot 1
          for (int32_t i = 2; i < Q; ++i) o[i] = int64_t{-1};
        } else {
          o[0] = t0;
          for (int32_t i = 1; i < Q; ++i) o[i] = int64_t{-1};
        }
      } else if (t[1] != d[1]) {
        if (t[1] == d[b_draft + 1]) {
          o[0] = t0;
          o[1] = t[1];
          o[2] = t[b_slot + 1];
          bwin = 23;  // Leaf 1 wins: copy slot b_slot+1 -> slot 2!
          for (int32_t i = 3; i < Q; ++i) o[i] = int64_t{-1};
        } else {
          o[0] = t0;
          o[1] = t[1];
          for (int32_t i = 2; i < Q; ++i) o[i] = int64_t{-1};
        }
      } else {
        int32_t first_rej = b_draft;
        for (int32_t i = 2; i < b_draft; ++i) {
          if (d[i] != t[i]) { first_rej = i; break; }
        }
        for (int32_t i = 0; i < Q; ++i) {
          o[i] = (i <= first_rej) ? t[i] : int64_t{-1};
        }
      }
    } else if (branch_depth == 0) {
      const int64_t t0 = t[0];
      if (t0 == d[0]) {
        int32_t first_rej = b_draft;
        for (int32_t i = 1; i < b_draft; ++i) {
          if (d[i] != t[i]) { first_rej = i; break; }
        }
        for (int32_t i = 0; i < Q; ++i) {
          o[i] = (i <= first_rej) ? t[i] : int64_t{-1};
        }
      } else if (t0 == d[b_draft]) {
        o[0] = t0;
        o[1] = t[b_slot];
        if (t[b_slot] == d[b_draft + 1]) {
          o[2] = t[b_slot + 1];
          bwin = 3;
        } else {
          o[2] = int64_t{-1};
          bwin = 2;
        }
        for (int32_t i = 3; i < Q; ++i) o[i] = int64_t{-1};
      } else {
        o[0] = t0;
        for (int32_t i = 1; i < Q; ++i) o[i] = int64_t{-1};
      }
    } else {
      // Depth-1 tree: Branch B forks from a0 (slot 1)!
      const int64_t t0 = t[0];
      if (t0 != d[0]) {
        o[0] = t0;
        for (int32_t i = 1; i < Q; ++i) o[i] = int64_t{-1};
      } else if (t[1] == d[1]) {
        // Branch A continues past a1: verify d[2 .. b_draft-1]
        int32_t first_rej = b_draft;
        for (int32_t i = 2; i < b_draft; ++i) {
          if (d[i] != t[i]) { first_rej = i; break; }
        }
        for (int32_t i = 0; i < Q; ++i) {
          o[i] = (i <= first_rej) ? t[i] : int64_t{-1};
        }
      } else if (t[1] == d[b_draft]) {
        // Depth-1 Branch B wins! committed = [a0, alt1, t[b_slot], (t[b_slot]==alt2 ? t[b_slot+1] : -1)]
        o[0] = t0;
        o[1] = t[1];
        o[2] = t[b_slot];
        if (t[b_slot] == d[b_draft + 1]) {
          o[3] = t[b_slot + 1];
          bwin = 14;  // Depth-1, L=4
        } else {
          o[3] = int64_t{-1};
          bwin = 13;  // Depth-1, L=3
        }
        for (int32_t i = 4; i < Q; ++i) o[i] = int64_t{-1};
      } else {
        // a0 matched, neither a1 nor alt1 matched -> emit [a0, t[1]]
        o[0] = t0;
        o[1] = t[1];
        for (int32_t i = 2; i < Q; ++i) o[i] = int64_t{-1};
      }
    }
    branch_b_win[r] = static_cast<int64_t>(bwin);
    s_bwin = bwin;
    s_is_tree3b = is_tree3b ? 1 : 0;
  }
  __syncthreads();
  const int32_t bwin = s_bwin;
  const int64_t src_b = (s_is_tree3b != 0 && bwin < 10) ? int64_t{6} : static_cast<int64_t>(b_slot);
  if (bwin >= 2 && embeddings != nullptr && emb_row_bytes > 0) {
    uint8_t* base = embeddings + r * Q * emb_row_bytes;
    auto copy_row = [&](int64_t src_slot, int64_t dst_slot) {
      const uint8_t* src = base + src_slot * emb_row_bytes;
      uint8_t* dst = base + dst_slot * emb_row_bytes;
      if ((emb_row_bytes & 15) == 0 &&
          ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
        const int64_t vecs = emb_row_bytes >> 4;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int64_t v = tid; v < vecs; v += blockDim.x) {
          dv[v] = sv[v];
        }
      } else {
        for (int64_t b = tid; b < emb_row_bytes; b += blockDim.x) {
          dst[b] = src[b];
        }
      }
    };
    if (bwin == 23) {
      copy_row(src_b + 1, 2);
    } else if (bwin < 10) {
      copy_row(src_b, 1);
      if (bwin >= 3) copy_row(src_b + 1, 2);
    } else {
      copy_row(src_b, 2);
      if (bwin >= 14) copy_row(src_b + 1, 3);
    }
  }
}
}  // namespace

torch::Tensor deepseek_v4_tree_2b_greedy_verify_tokens(
    const torch::Tensor& draft_tokens,
    const torch::Tensor& target_tokens,
    const torch::Tensor& positions,
    const torch::Tensor& output,
    const torch::Tensor& branch_b_win_out,
    const torch::Tensor& embeddings_inout) {
  CHECK_EQ(draft_tokens.dim(), 2);
  CHECK_EQ(target_tokens.dim(), 2);
  const int32_t K = static_cast<int32_t>(draft_tokens.size(1));
  const int32_t Q = static_cast<int32_t>(target_tokens.size(1));
  CHECK(Q == K + 1 && (Q == 6 || Q == 8 || Q == 10));
  CHECK_EQ(target_tokens.size(0), draft_tokens.size(0));
  CHECK_EQ(output.sizes(), target_tokens.sizes());
  CHECK_EQ(branch_b_win_out.numel(), draft_tokens.size(0));
  const XLLMOptionalDeviceGuard guard(target_tokens.device());
  torch::Tensor pos_c = (positions.dim() == 2 ? positions.select(0, 0) : positions).contiguous();
  uint8_t* emb_ptr = nullptr;
  int64_t emb_row_bytes = 0;
  if (embeddings_inout.defined() && embeddings_inout.numel() > 0 &&
      embeddings_inout.is_contiguous() &&
      embeddings_inout.size(0) == draft_tokens.size(0) &&
      embeddings_inout.size(1) == Q) {
    emb_ptr = static_cast<uint8_t*>(embeddings_inout.data_ptr());
    emb_row_bytes = (embeddings_inout.numel() / (draft_tokens.size(0) * Q)) *
                    static_cast<int64_t>(embeddings_inout.element_size());
  }
  const auto stream = current_musa_stream(target_tokens.device());
  static const int32_t w10e_t2l_ver = []() {
    const char* e = std::getenv("XLLM_DSV41_W10E_TREE_2L");
    return (e && e[0] == '1') ? 1 : 0;
  }();
  if (pos_c.scalar_type() == torch::kInt64) {
    dsv4_tree_2b_greedy_verify_kernel<int64_t><<<static_cast<uint32_t>(draft_tokens.size(0)), 256, 0, stream>>>(
        draft_tokens.data_ptr<int64_t>(), target_tokens.data_ptr<int64_t>(),
        pos_c.data_ptr<int64_t>(), output.data_ptr<int64_t>(),
        branch_b_win_out.data_ptr<int64_t>(), emb_ptr, emb_row_bytes, K, Q, w10e_t2l_ver);
  } else {
    dsv4_tree_2b_greedy_verify_kernel<int32_t><<<static_cast<uint32_t>(draft_tokens.size(0)), 256, 0, stream>>>(
        draft_tokens.data_ptr<int64_t>(), target_tokens.data_ptr<int64_t>(),
        pos_c.data_ptr<int32_t>(), output.data_ptr<int64_t>(),
        branch_b_win_out.data_ptr<int64_t>(), emb_ptr, emb_row_bytes, K, Q, w10e_t2l_ver);
  }
  check_musa_kernel_launch("dsv4 tree 2b greedy verify");
  return output;
}

thread_local bool dsv4_graph_capture_warmup = false;

void deepseek_v4_set_graph_capture_warmup(bool enabled) {
  dsv4_graph_capture_warmup = enabled;
}

bool deepseek_v4_graph_capture_warmup() {
  return dsv4_graph_capture_warmup;
}

namespace {

constexpr int32_t kGatherCacheBlockSize = 256;
constexpr int32_t kMusaWarpSize = 32;
constexpr int32_t kHcPreCombineBlockSize = 256;
constexpr int32_t kHcPost2DBlockSize = 256;
constexpr int32_t kHcPost2DHiddenTile = 512;
constexpr int32_t kHcMetadataBlockSize = 32;
constexpr int32_t kHcMaxMult = 16;
constexpr int32_t kScatterCacheBlockSize = 256;
constexpr int32_t kModel1PackBlockSize = 256;
constexpr int32_t kIndexerCacheBlockSize = 256;
constexpr int32_t kIndexerRadixTopk = 512;
constexpr int32_t kVerifyIndexThreads = 128;
constexpr int32_t kVerifyIndicesPerThread = 4;
constexpr int32_t kVerifyIndexCount =
    kVerifyIndexThreads * kVerifyIndicesPerThread;

template <typename Visible>
__global__ void dsv41_indexer_filter_selected_kernel(
    const float* __restrict__ scores,
    const int64_t* __restrict__ indices,
    const Visible* __restrict__ visible,
    int32_t* __restrict__ output,
    int32_t width,
    int64_t index_stride) {
  using BlockSort = cub::
      BlockRadixSort<uint32_t, kVerifyIndexThreads, kVerifyIndicesPerThread>;
  __shared__ typename BlockSort::TempStorage sort_storage;
  const int32_t row = blockIdx.x;
  const int64_t limit = visible[row];
  const int32_t start = threadIdx.x * kVerifyIndicesPerThread;
  uint32_t keys[kVerifyIndicesPerThread];
#pragma unroll
  for (int32_t i = 0; i < kVerifyIndicesPerThread; ++i) {
    keys[i] = static_cast<uint32_t>(
        indices[static_cast<int64_t>(row) * index_stride + start + i]);
  }
  // The upstream selector returns valid columns in the 16-bit score row.
  BlockSort(sort_storage).Sort(keys, /*begin_bit=*/0, /*end_bit=*/16);
#pragma unroll
  for (int32_t i = 0; i < kVerifyIndicesPerThread; ++i) {
    const int32_t slot = row * kVerifyIndexCount + start + i;
    const uint32_t ix = keys[i];
    if (ix >= static_cast<uint32_t>(width) || ix >= limit) {
      output[slot] = -1;
      continue;
    }
    const float score = scores[static_cast<int64_t>(row) * width + ix];
    output[slot] =
        score > -INFINITY && score < INFINITY ? static_cast<int32_t>(ix) : -1;
  }
}

constexpr int32_t kIndexerRadixThreads = 1024;
constexpr int32_t kIndexerRadixBins = 256;
constexpr int32_t kIndexerRadixSmemBytes = 32 * 1024;
constexpr int32_t kIndexerMaxHeads = 128;
constexpr int32_t kLogicalToPhysicalBlockSize = 256;
constexpr int32_t kCompressPoolBlockSize = 256;
constexpr int32_t kCompressPoolC128BlockSize = 256;
constexpr int32_t kCompressPoolC128Warps =
    kCompressPoolC128BlockSize / kMusaWarpSize;
constexpr int32_t kCompressPoolC128DimsPerWarp = 4;
constexpr int32_t kCompressPoolC128DimsPerBlock =
    kCompressPoolC128Warps * kCompressPoolC128DimsPerWarp;
constexpr int32_t kCompressDecodeC4BlockSize = 256;
constexpr int32_t kCompressDecodeC128BlockSize = 256;
constexpr int32_t kCompressDecodeSequenceC4BlockSize = 256;
constexpr int64_t kModel1HeadDim = 512;
constexpr int64_t kModel1NopeDim = 448;
constexpr int64_t kModel1RopeDim = 64;
constexpr int64_t kModel1QuantGroup = 64;
constexpr int64_t kModel1NumScales = 7;
constexpr int64_t kModel1PayloadBytes = 576;
constexpr int64_t kModel1ScaleBytes = 8;
constexpr int64_t kModel1BytesPerToken = 584;

musaStream_t current_dsv4_cache_stream() {
  // Graph capture is entered through torch_musa's MUSA stream guard. The
  // CUDA-compatible accessor can still return its mapped caller stream while
  // that guard is active, which makes cache kernels escape capture. Prefer the
  // native MUSA stream during capture; retain the CUDA-mapped stream for eager
  // execution because that is the established service ordering.
  if (is_stream_capturing()) {
    return c10::musa::getCurrentMUSAStream().stream();
  }
  // The MUSA build is compiled through musamapping, so CUDA stream APIs map
  // to the caller's active MUSA stream.  Keep cache kernels on the same stream
  // API as the surrounding attention, RoPE, HC and MoE kernels.  Mixing the
  // native c10::musa accessor here with c10::cuda at every producer/consumer
  // boundary selected a different stream in the service runtime: the 2.5K
  // prefill regressed from about 2 s to 9.5 s and long decode became
  // nondeterministic even with the experimental decode kernel disabled.
#if defined(USE_MUSA)
  return c10::musa::getCurrentMUSAStream().stream();
#else
  return c10::cuda::getCurrentCUDAStream();
#endif
}

thread_local musaEvent_t dsv4_model1_pack_event = nullptr;
thread_local bool dsv4_model1_pack_event_recorded = false;

void check_musa_runtime(musaError_t status) {
  CHECK(status == musaSuccess)
      << "DeepSeek-V4 MUSA runtime call failed: " << musaGetErrorString(status);
}

bool dsv4_musa_cache_gather_sync_enabled() { return false; }

bool dsv4_musa_cache_scatter_sync_enabled() { return false; }

bool dsv4_musa_indexer_single_kernel_topk_enabled() { return false; }

bool dsv4_musa_indexer_radix_topk_enabled() { return true; }

bool dsv4_musa_indexer_fused_score_radix_enabled() { return true; }

bool dsv4_musa_indexer_warp_score_enabled() { return true; }

template <typename scalar_t>
__global__ void __launch_bounds__(kCompressPoolBlockSize, 1)
    dsv4_compress_pool_kernel(const scalar_t* __restrict__ kv,
                              const float* __restrict__ score,
                              const float* __restrict__ ape,
                              scalar_t* __restrict__ output,
                              int64_t compress_ratio,
                              int64_t head_dim,
                              int64_t compressor_coeff) {
  const int64_t compressed_row = blockIdx.x;
  const int64_t width = compressor_coeff * head_dim;
  const int64_t candidate_count = compressor_coeff * compress_ratio;

  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    float max_score = -INFINITY;
    for (int64_t candidate = 0; candidate < candidate_count; ++candidate) {
      int64_t token = 0;
      int64_t source_dim = dim;
      int64_t ape_row = candidate;
      if (compressor_coeff == 2) {
        if (candidate < compress_ratio) {
          if (compressed_row == 0) {
            continue;
          }
          token = (compressed_row - 1) * compress_ratio + candidate;
        } else {
          const int64_t local = candidate - compress_ratio;
          token = compressed_row * compress_ratio + local;
          source_dim = head_dim + dim;
          ape_row = local;
        }
      } else {
        token = compressed_row * compress_ratio + candidate;
      }
      const float candidate_score =
          score[token * width + source_dim] + ape[ape_row * width + source_dim];
      max_score = fmaxf(max_score, candidate_score);
    }

    float denominator = 0.0f;
    float weighted_sum = 0.0f;
    for (int64_t candidate = 0; candidate < candidate_count; ++candidate) {
      int64_t token = 0;
      int64_t source_dim = dim;
      int64_t ape_row = candidate;
      if (compressor_coeff == 2) {
        if (candidate < compress_ratio) {
          if (compressed_row == 0) {
            continue;
          }
          token = (compressed_row - 1) * compress_ratio + candidate;
        } else {
          const int64_t local = candidate - compress_ratio;
          token = compressed_row * compress_ratio + local;
          source_dim = head_dim + dim;
          ape_row = local;
        }
      } else {
        token = compressed_row * compress_ratio + candidate;
      }
      const float candidate_score =
          score[token * width + source_dim] + ape[ape_row * width + source_dim];
      const float weight = expf(candidate_score - max_score);
      denominator += weight;
      weighted_sum +=
          weight * musa_convert_to_float(kv[token * width + source_dim]);
    }
    output[compressed_row * head_dim + dim] =
        static_cast<scalar_t>(weighted_sum / denominator);
  }
}

template <typename scalar_t>
__global__ void __launch_bounds__(kCompressPoolC128BlockSize, 1)
    dsv4_compress_pool_c128_kernel(const scalar_t* __restrict__ kv,
                                   const float* __restrict__ score,
                                   const float* __restrict__ ape,
                                   scalar_t* __restrict__ output,
                                   int64_t head_dim) {
  constexpr int64_t kCompressRatio = 128;
  const int64_t compressed_row = blockIdx.x;
  const int64_t warp = threadIdx.x / kMusaWarpSize;
  const int64_t lane = threadIdx.x % kMusaWarpSize;
  const int64_t dim_begin = blockIdx.y * kCompressPoolC128DimsPerBlock + warp;
  const int64_t dim_limit = dim_begin + kCompressPoolC128DimsPerBlock;
  const int64_t dim_end = dim_limit < head_dim ? dim_limit : head_dim;
  for (int64_t dim = dim_begin; dim < dim_end; dim += kCompressPoolC128Warps) {
    float max_score = -INFINITY;
    for (int64_t candidate = lane; candidate < kCompressRatio;
         candidate += kMusaWarpSize) {
      const int64_t token = compressed_row * kCompressRatio + candidate;
      max_score = fmaxf(
          max_score,
          score[token * head_dim + dim] + ape[candidate * head_dim + dim]);
    }
    for (int offset = kMusaWarpSize / 2; offset > 0; offset /= 2) {
      max_score =
          fmaxf(max_score, __shfl_xor_sync(0xffffffffU, max_score, offset));
    }

    float denominator = 0.0f;
    float weighted_sum = 0.0f;
    for (int64_t candidate = lane; candidate < kCompressRatio;
         candidate += kMusaWarpSize) {
      const int64_t token = compressed_row * kCompressRatio + candidate;
      const float candidate_score =
          score[token * head_dim + dim] + ape[candidate * head_dim + dim];
      const float weight = expf(candidate_score - max_score);
      denominator += weight;
      weighted_sum +=
          weight * musa_convert_to_float(kv[token * head_dim + dim]);
    }
    for (int offset = kMusaWarpSize / 2; offset > 0; offset /= 2) {
      denominator += __shfl_xor_sync(0xffffffffU, denominator, offset);
      weighted_sum += __shfl_xor_sync(0xffffffffU, weighted_sum, offset);
    }
    if (lane == 0) {
      output[compressed_row * head_dim + dim] =
          static_cast<scalar_t>(weighted_sum / denominator);
    }
  }
}

// Decode counterpart of SGLang's DeepSeek-V4 C4 compression kernel. xLLM
// keeps KV and gate projections in separate persistent state tensors, so the
// packed donor ABI is expressed directly against those tensors here. One
// thread owns one output dimension, which makes the state update, eight-way
// softmax pooling, and four-row history rotation race-free without host-side
// index_put/cat/softmax/mul/sum/copy launches.
template <typename scalar_t>
__global__ void __launch_bounds__(kCompressDecodeC4BlockSize, 1)
    dsv4_compress_decode_c4_kernel(float* __restrict__ kv_state,
                                   float* __restrict__ score_state,
                                   const scalar_t* __restrict__ kv_step,
                                   const scalar_t* __restrict__ score_step,
                                   const float* __restrict__ ape,
                                   scalar_t* __restrict__ output,
                                   int64_t head_dim,
                                   int64_t ratio_position,
                                   bool at_boundary,
                                   bool emit_output) {
  constexpr int64_t kRatio = 4;
  constexpr int64_t kCoeff = 2;
  constexpr int64_t kStateRows = kRatio * kCoeff;
  const int64_t width = kCoeff * head_dim;
  for (int64_t dim = blockIdx.x * blockDim.x + threadIdx.x; dim < head_dim;
       dim += gridDim.x * blockDim.x) {
    const int64_t current_row = kRatio + ratio_position;
    const int64_t current_offset = current_row * width;
    const int64_t ape_offset = ratio_position * width;
    kv_state[current_offset + dim] = musa_convert_to_float(kv_step[dim]);
    kv_state[current_offset + head_dim + dim] =
        musa_convert_to_float(kv_step[head_dim + dim]);
    score_state[current_offset + dim] =
        musa_convert_to_float(score_step[dim]) + ape[ape_offset + dim];
    score_state[current_offset + head_dim + dim] =
        musa_convert_to_float(score_step[head_dim + dim]) +
        ape[ape_offset + head_dim + dim];

    // In state-only mode the caller still performs the exact Torch boundary
    // pool and ring rotation after this launch. Do not rotate the ring before
    // that pool, otherwise the four history rows would be overwritten before
    // they are read.
    if (!at_boundary || !emit_output) {
      continue;
    }

    if (emit_output) {
      float max_score = -INFINITY;
      for (int64_t row = 0; row < kRatio; ++row) {
        max_score = fmaxf(max_score, score_state[row * width + dim]);
      }
      for (int64_t row = kRatio; row < kStateRows; ++row) {
        max_score = fmaxf(max_score, score_state[row * width + head_dim + dim]);
      }

      float denominator = 0.0f;
      float weighted_sum = 0.0f;
      for (int64_t row = 0; row < kRatio; ++row) {
        const float weight = expf(score_state[row * width + dim] - max_score);
        denominator += weight;
        weighted_sum += weight * kv_state[row * width + dim];
      }
      for (int64_t row = kRatio; row < kStateRows; ++row) {
        const int64_t offset = row * width + head_dim + dim;
        const float weight = expf(score_state[offset] - max_score);
        denominator += weight;
        weighted_sum += weight * kv_state[offset];
      }
      output[dim] = static_cast<scalar_t>(weighted_sum / denominator);
    }

    // Preserve the just-compressed four-token group as the history candidate
    // for the next C4 boundary. Each thread owns both coefficient columns for
    // its dimension, so these copies cannot race.
    for (int64_t row = 0; row < kRatio; ++row) {
      const int64_t dst = row * width;
      const int64_t src = (kRatio + row) * width;
      kv_state[dst + dim] = kv_state[src + dim];
      kv_state[dst + head_dim + dim] = kv_state[src + head_dim + dim];
      score_state[dst + dim] = score_state[src + dim];
      score_state[dst + head_dim + dim] = score_state[src + head_dim + dim];
    }
  }
}

// Sequence form of the C4 state machine above. Each thread still owns one
// output dimension, but walks every suffix token before returning. This keeps
// the same update/pool/rotate order while replacing O(tokens) host launches
// with one launch for a prefix-cache suffix.
template <typename scalar_t>
__global__ void __launch_bounds__(kCompressDecodeSequenceC4BlockSize, 1)
    dsv4_compress_decode_sequence_c4_kernel(
        float* __restrict__ kv_state,
        float* __restrict__ score_state,
        const scalar_t* __restrict__ kv_steps,
        int64_t kv_step_stride,
        const scalar_t* __restrict__ score_steps,
        int64_t score_step_stride,
        const float* __restrict__ ape,
        scalar_t* __restrict__ output,
        int64_t token_count,
        int64_t head_dim,
        int64_t absolute_start_position) {
  constexpr int64_t kRatio = 4;
  constexpr int64_t kCoeff = 2;
  constexpr int64_t kStateRows = kRatio * kCoeff;
  const int64_t width = kCoeff * head_dim;
  for (int64_t dim = blockIdx.x * blockDim.x + threadIdx.x; dim < head_dim;
       dim += gridDim.x * blockDim.x) {
    int64_t output_row = 0;
    for (int64_t token = 0; token < token_count; ++token) {
      const int64_t absolute_position = absolute_start_position + token;
      const int64_t ratio_position = absolute_position % kRatio;
      const int64_t current_row = kRatio + ratio_position;
      const int64_t current_offset = current_row * width;
      const int64_t ape_offset = ratio_position * width;
      const scalar_t* kv_step = kv_steps + token * kv_step_stride;
      const scalar_t* score_step = score_steps + token * score_step_stride;
      kv_state[current_offset + dim] = musa_convert_to_float(kv_step[dim]);
      kv_state[current_offset + head_dim + dim] =
          musa_convert_to_float(kv_step[head_dim + dim]);
      score_state[current_offset + dim] =
          musa_convert_to_float(score_step[dim]) + ape[ape_offset + dim];
      score_state[current_offset + head_dim + dim] =
          musa_convert_to_float(score_step[head_dim + dim]) +
          ape[ape_offset + head_dim + dim];

      if ((absolute_position + 1) % kRatio != 0) {
        continue;
      }

      float max_score = -INFINITY;
      for (int64_t row = 0; row < kRatio; ++row) {
        max_score = fmaxf(max_score, score_state[row * width + dim]);
      }
      for (int64_t row = kRatio; row < kStateRows; ++row) {
        max_score =
            fmaxf(max_score, score_state[row * width + head_dim + dim]);
      }

      float denominator = 0.0f;
      float weighted_sum = 0.0f;
      for (int64_t row = 0; row < kRatio; ++row) {
        const float weight = expf(score_state[row * width + dim] - max_score);
        denominator += weight;
        weighted_sum += weight * kv_state[row * width + dim];
      }
      for (int64_t row = kRatio; row < kStateRows; ++row) {
        const int64_t offset = row * width + head_dim + dim;
        const float weight = expf(score_state[offset] - max_score);
        denominator += weight;
        weighted_sum += weight * kv_state[offset];
      }
      output[output_row * head_dim + dim] =
          static_cast<scalar_t>(weighted_sum / denominator);
      ++output_row;

      for (int64_t row = 0; row < kRatio; ++row) {
        const int64_t dst = row * width;
        const int64_t src = (kRatio + row) * width;
        kv_state[dst + dim] = kv_state[src + dim];
        kv_state[dst + head_dim + dim] = kv_state[src + head_dim + dim];
        score_state[dst + dim] = score_state[src + dim];
        score_state[dst + head_dim + dim] =
            score_state[src + head_dim + dim];
      }
    }
  }
}

// Unlike the suffix-prefill helper above, Graph decode must not capture the
// absolute position or boundary count as host scalar arguments. Keep output
// capacity fixed and determine the state row and valid outputs on device.
template <typename scalar_t, typename position_t, int32_t Ratio>
__global__ void __launch_bounds__(kCompressDecodeSequenceC4BlockSize, 1)
    dsv4_compress_decode_sequence_graph_kernel(
        float* __restrict__ kv_state,
        float* __restrict__ score_state,
        const scalar_t* __restrict__ kv_steps,
        int64_t kv_stride,
        const scalar_t* __restrict__ score_steps,
        int64_t score_stride,
        const float* __restrict__ ape,
        const position_t* __restrict__ start_position,
        scalar_t* __restrict__ output,
        int64_t token_count,
        int64_t head_dim,
        int64_t output_capacity) {
  constexpr int32_t kCoeff = Ratio == 4 ? 2 : 1;
  constexpr int32_t kRows = Ratio * kCoeff;
  const int64_t width = kCoeff * head_dim;
  const int64_t start = static_cast<int64_t>(start_position[0]);
  for (int64_t dim = blockIdx.x * blockDim.x + threadIdx.x; dim < head_dim;
       dim += gridDim.x * blockDim.x) {
    int64_t output_row = 0;
    for (int64_t token = 0; token < token_count && start >= 0; ++token) {
      const int64_t position = (start + token) % Ratio;
      const int64_t row = (kCoeff - 1) * Ratio + position;
      for (int32_t coeff = 0; coeff < kCoeff; ++coeff) {
        const int64_t col = coeff * head_dim + dim;
        kv_state[row * width + col] =
            musa_convert_to_float(kv_steps[token * kv_stride + col]);
        score_state[row * width + col] =
            musa_convert_to_float(score_steps[token * score_stride + col]) +
            ape[position * width + col];
      }
      if (position != Ratio - 1) {
        continue;
      }
      float max_score = -INFINITY;
      for (int32_t candidate = 0; candidate < kRows; ++candidate) {
        const int64_t col = (candidate / Ratio) * head_dim + dim;
        max_score = fmaxf(max_score, score_state[candidate * width + col]);
      }
      float denominator = 0.0f;
      float weighted_sum = 0.0f;
      for (int32_t candidate = 0; candidate < kRows; ++candidate) {
        const int64_t col = (candidate / Ratio) * head_dim + dim;
        const int64_t offset = candidate * width + col;
        const float weight = expf(score_state[offset] - max_score);
        denominator += weight;
        weighted_sum += weight * kv_state[offset];
      }
      if (output_row < output_capacity) {
        output[output_row * head_dim + dim] =
            static_cast<scalar_t>(weighted_sum / denominator);
      }
      ++output_row;
      if constexpr (Ratio == 4) {
        for (int32_t history_row = 0; history_row < Ratio; ++history_row) {
          for (int32_t coeff = 0; coeff < kCoeff; ++coeff) {
            const int64_t col = coeff * head_dim + dim;
            const int64_t dst = history_row * width + col;
            const int64_t src = (Ratio + history_row) * width + col;
            kv_state[dst] = kv_state[src];
            score_state[dst] = score_state[src];
          }
        }
      }
    }
    for (; output_row < output_capacity; ++output_row) {
      output[output_row * head_dim + dim] = static_cast<scalar_t>(0.0f);
    }
  }
}

// C128 is rare (one pool per 128 decode tokens) but the state write happens on
// every token. Match SGLang's low-launch serial-per-dimension kernel here; the
// more expensive 128-row loop only runs at a compression boundary.
template <typename scalar_t>
__global__ void __launch_bounds__(kCompressDecodeC128BlockSize, 1)
    dsv4_compress_decode_c128_kernel(float* __restrict__ kv_state,
                                     float* __restrict__ score_state,
                                     const scalar_t* __restrict__ kv_step,
                                     const scalar_t* __restrict__ score_step,
                                     const float* __restrict__ ape,
                                     scalar_t* __restrict__ output,
                                     int64_t head_dim,
                                     int64_t ratio_position,
                                     bool at_boundary,
                                     bool emit_output) {
  constexpr int64_t kRatio = 128;
  for (int64_t dim = blockIdx.x * blockDim.x + threadIdx.x; dim < head_dim;
       dim += gridDim.x * blockDim.x) {
    const int64_t current_offset = ratio_position * head_dim + dim;
    kv_state[current_offset] = musa_convert_to_float(kv_step[dim]);
    score_state[current_offset] = musa_convert_to_float(score_step[dim]) +
                                  ape[ratio_position * head_dim + dim];
    if (!at_boundary || !emit_output) {
      continue;
    }

    float max_score = -INFINITY;
    for (int64_t row = 0; row < kRatio; ++row) {
      max_score = fmaxf(max_score, score_state[row * head_dim + dim]);
    }

    float denominator = 0.0f;
    float weighted_sum = 0.0f;
    for (int64_t row = 0; row < kRatio; ++row) {
      const int64_t offset = row * head_dim + dim;
      const float weight = expf(score_state[offset] - max_score);
      denominator += weight;
      weighted_sum += weight * kv_state[offset];
    }
    output[dim] = static_cast<scalar_t>(weighted_sum / denominator);
  }
}

template <typename index_t, typename vec_t>
__global__ void __launch_bounds__(kScatterCacheBlockSize, 1)
    dsv4_scatter_cache_kernel(const char* __restrict__ values,
                              char* __restrict__ cache,
                              const index_t* __restrict__ slot_ids,
                              int64_t update_rows,
                              int64_t cache_rows,
                              int64_t row_bytes) {
  const int64_t row = blockIdx.x;
  if (row >= update_rows) {
    return;
  }

  const int64_t slot = static_cast<int64_t>(slot_ids[row]);
  if (slot < 0 || slot >= cache_rows) {
    return;
  }

  const int64_t vec_count = row_bytes / static_cast<int64_t>(sizeof(vec_t));
  const vec_t* src = reinterpret_cast<const vec_t*>(values + row * row_bytes);
  vec_t* dst = reinterpret_cast<vec_t*>(cache + slot * row_bytes);
  for (int64_t idx = threadIdx.x; idx < vec_count; idx += blockDim.x) {
    dst[idx] = src[idx];
  }
}

template <typename Index>
__global__ void __launch_bounds__(kScatterCacheBlockSize, 1)
    dsv41_scatter_small_cache_kernel(const uint16_t* __restrict__ values,
                                     uint16_t* __restrict__ cache,
                                     const Index* __restrict__ slots,
                                     int64_t rows,
                                     int64_t cache_rows,
                                     int64_t width) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t slot = static_cast<int64_t>(slots[row]);
  if (slot < 0 || slot >= cache_rows) {
    return;
  }
  // At most six rows: resolve duplicate destinations without a sort or
  // dynamic output allocation. Only the last row can write a given slot.
  for (int64_t later = row + 1; later < rows; ++later) {
    if (static_cast<int64_t>(slots[later]) == slot) {
      return;
    }
  }
  for (int64_t column = threadIdx.x; column < width; column += blockDim.x) {
    cache[slot * width + column] = values[row * width + column];
  }
}

// Resolve at most 512 destinations entirely on-device. One CTA owns an
// input row; parallel duplicate detection preserves stable last-write wins.
template <typename Index>
__global__ void __launch_bounds__(kScatterCacheBlockSize, 1)
    dsv41_scatter_prefill_cache_kernel(const uint16_t* __restrict__ values,
                                       uint16_t* __restrict__ cache,
                                       const Index* __restrict__ slots,
                                       int64_t rows,
                                       int64_t cache_rows,
                                       int64_t width) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t slot = static_cast<int64_t>(slots[row]);
  if (slot < 0 || slot >= cache_rows) {
    return;  // Uniform for the whole CTA, before either barrier.
  }
  __shared__ int has_later;
  if (threadIdx.x == 0) {
    has_later = 0;
  }
  __syncthreads();
  for (int64_t later = row + 1 + threadIdx.x; later < rows;
       later += blockDim.x) {
    if (static_cast<int64_t>(slots[later]) == slot) {
      atomicExch(&has_later, 1);
    }
  }
  __syncthreads();
  if (has_later != 0) {
    return;
  }
  for (int64_t column = threadIdx.x; column < width; column += blockDim.x) {
    cache[slot * width + column] = values[row * width + column];
  }
}

template <typename Index>
void launch_dsv41_scatter_prefill_cache(const torch::Tensor& cache,
                                        const torch::Tensor& slots,
                                        const torch::Tensor& values) {
  const int64_t width = cache.size(-1);
  dsv41_scatter_prefill_cache_kernel<Index>
      <<<static_cast<uint32_t>(slots.numel()),
         kScatterCacheBlockSize,
         0,
         c10::musa::getCurrentMUSAStream().stream()>>>(
          reinterpret_cast<const uint16_t*>(values.data_ptr()),
          reinterpret_cast<uint16_t*>(cache.data_ptr()),
          slots.data_ptr<Index>(),
          slots.numel(),
          cache.numel() / width,
          width);
}

// Claim each physical slot before copying any payload. The greatest row
// preserves latest-wins semantics even when the table reuses physical blocks.
template <typename Index, bool Claim>
__global__ void dsv41_scatter_wide_prefill_cache_kernel(
    const Index* __restrict__ table,
    const uint16_t* __restrict__ values,
    uint16_t* __restrict__ cache,
    int32_t* __restrict__ owners,
    int64_t start_position,
    int32_t rows,
    int64_t table_blocks,
    int64_t cache_blocks,
    int64_t block_rows,
    int64_t width) {
  const int32_t row = static_cast<int32_t>(
      Claim ? blockIdx.x * blockDim.x + threadIdx.x : blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int64_t position = start_position + row;
  const int64_t block = table[(position / block_rows) % table_blocks];
  if (block < 0 || block >= cache_blocks) {
    return;
  }
  const int64_t slot = block * block_rows + position % block_rows;
  if constexpr (Claim) {
    atomicMax(owners + slot, row + 1);
  } else if (owners[slot] == row + 1) {
    for (int64_t column = threadIdx.x; column < width; column += blockDim.x) {
      cache[slot * width + column] = values[row * width + column];
    }
  }
}

template <typename Index>
__global__ void __launch_bounds__(256)
    dsv41_table_next_dup_kernel(const Index* __restrict__ table,
                                int32_t* __restrict__ next_dup,
                                int32_t table_blocks) {
  __shared__ int64_t s_tbl[1024];
  for (int i = threadIdx.x; i < table_blocks; i += blockDim.x) {
    s_tbl[i] = static_cast<int64_t>(table[i]);
  }
  __syncthreads();
  for (int b = threadIdx.x; b < table_blocks; b += blockDim.x) {
    const int64_t blk = s_tbl[b];
    int32_t dist = 1000000000;
    if (blk >= 0) {
      for (int m = 1; m < table_blocks; ++m) {
        int nb = b + m;
        if (nb >= table_blocks) nb -= table_blocks;
        if (s_tbl[nb] == blk) {
          dist = m;
          break;
        }
      }
    }
    next_dup[b] = dist;
  }
}

template <typename Index>
__global__ void __launch_bounds__(64)
    dsv41_scatter_wide_prefill_cache_fast_vec8_kernel(
        const Index* __restrict__ table,
        const int32_t* __restrict__ next_dup,
        const uint4* __restrict__ values_v,
        uint4* __restrict__ cache_v,
        int64_t start_position,
        int32_t active_start,
        int32_t rows,
        int64_t table_blocks,
        int64_t cache_blocks,
        int64_t block_rows,
        int64_t vec_width) {
  __shared__ int64_t s_slot;
  const int32_t row = active_start + static_cast<int32_t>(blockIdx.x);
  if (threadIdx.x == 0) {
    const int64_t position = start_position + row;
    const int64_t b = (position / block_rows) % table_blocks;
    const int64_t blk = static_cast<int64_t>(table[b]);
    int64_t win_slot = -1;
    if (blk >= 0 && blk < cache_blocks) {
      const int64_t d = static_cast<int64_t>(next_dup[b]);
      if (d >= table_blocks || row + d * block_rows >= rows) {
        win_slot = blk * block_rows + (position % block_rows);
      }
    }
    s_slot = win_slot;
  }
  __syncthreads();
  const int64_t slot = s_slot;
  if (slot < 0) return;
  const uint4* src = values_v + static_cast<int64_t>(row) * vec_width;
  uint4* dst = cache_v + slot * vec_width;
  for (int64_t c = threadIdx.x; c < vec_width; c += blockDim.x) {
    dst[c] = src[c];
  }
}

template <typename Index>
void launch_dsv41_scatter_wide_prefill_cache(const torch::Tensor& cache,
                                             const torch::Tensor& table,
                                             int64_t start_position,
                                             const torch::Tensor& values) {
  const auto stream = c10::musa::getCurrentMUSAStream().stream();
  const int32_t rows = static_cast<int32_t>(values.size(0));
  const int64_t table_blocks = table.size(1);
  const int64_t block_rows = cache.size(1);
  const int64_t width = cache.size(2);
  // W4.5-FastSWACommit: 1-CTA next_dup_dist (<2us, static 4KB buf) + O(1) uint4 scatter
  // for ANY table_blocks <= 1024 (covers 250-block 32K SWA tables!). 0 owners alloc!
  if (table_blocks <= 1024 && (width & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(values.data_ptr()) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(cache.data_ptr()) & 15) == 0) {
    const int64_t ring_cap = table_blocks * block_rows;
    const int32_t active_start =
        rows > ring_cap ? static_cast<int32_t>(rows - ring_cap) : 0;
    const int32_t active_rows = rows - active_start;
    if (active_rows > 0) {
      auto get_dup_buf = [&](const torch::Device& dev) -> torch::Tensor& {
        static std::mutex mu;
        static std::unordered_map<int, torch::Tensor> map;
        std::lock_guard<std::mutex> lk(mu);
        auto& t = map[dev.index()];
        if (!t.defined()) {
          t = torch::empty({1024},
                           torch::TensorOptions().dtype(torch::kInt32).device(dev));
        }
        return t;
      };
      torch::Tensor& dup_buf = get_dup_buf(table.device());
      dsv41_table_next_dup_kernel<Index><<<1, 256, 0, stream>>>(
          table.data_ptr<Index>(),
          dup_buf.data_ptr<int32_t>(),
          static_cast<int32_t>(table_blocks));
      dsv41_scatter_wide_prefill_cache_fast_vec8_kernel<Index>
          <<<static_cast<uint32_t>(active_rows), 64, 0, stream>>>(
              table.data_ptr<Index>(),
              dup_buf.data_ptr<int32_t>(),
              reinterpret_cast<const uint4*>(values.data_ptr()),
              reinterpret_cast<uint4*>(cache.data_ptr()),
              start_position,
              active_start,
              rows,
              table_blocks,
              cache.size(0),
              block_rows,
              width >> 3);
      check_musa_kernel_launch("dsv41 fast wide prefill cache commit vec8");
    }
    return;
  }
  torch::Tensor owners = torch::zeros({cache.size(0) * cache.size(1)},
                                      table.options().dtype(torch::kInt32));
  constexpr int32_t kOwnerThreads = 128;
  const Index* blocks = table.data_ptr<Index>();
  const auto* input = reinterpret_cast<const uint16_t*>(values.data_ptr());
  auto* output = reinterpret_cast<uint16_t*>(cache.data_ptr());
  int32_t* owner = owners.data_ptr<int32_t>();
  dsv41_scatter_wide_prefill_cache_kernel<Index, true>
      <<<(rows + kOwnerThreads - 1) / kOwnerThreads,
         kOwnerThreads,
         0,
         stream>>>(blocks,
                   input,
                   output,
                   owner,
                   start_position,
                   rows,
                   table.size(1),
                   cache.size(0),
                   cache.size(1),
                   cache.size(2));
  check_musa_kernel_launch("dsv41 wide prefill cache ownership");
  dsv41_scatter_wide_prefill_cache_kernel<Index, false>
      <<<rows, kScatterCacheBlockSize, 0, stream>>>(blocks,
                                                    input,
                                                    output,
                                                    owner,
                                                    start_position,
                                                    rows,
                                                    table.size(1),
                                                    cache.size(0),
                                                    cache.size(1),
                                                    cache.size(2));
  check_musa_kernel_launch("dsv41 wide prefill cache commit");
}

template <typename Index>
void launch_dsv41_scatter_small_cache(const torch::Tensor& cache,
                                      const torch::Tensor& slots,
                                      const torch::Tensor& values) {
  const int64_t width = cache.size(-1);
  dsv41_scatter_small_cache_kernel<Index>
      <<<static_cast<uint32_t>(slots.numel()),
         kScatterCacheBlockSize,
         0,
         c10::musa::getCurrentMUSAStream().stream()>>>(
          reinterpret_cast<const uint16_t*>(values.data_ptr()),
          reinterpret_cast<uint16_t*>(cache.data_ptr()),
          slots.data_ptr<Index>(),
          slots.numel(),
          cache.numel() / width,
          width);
}

template <typename scalar_t, typename index_t>
__global__ void __launch_bounds__(kScatterCacheBlockSize, 1)
    dsv4_scatter_flashmla_cache_kernel(const scalar_t* __restrict__ values,
                                       scalar_t* __restrict__ cache,
                                       const index_t* __restrict__ slot_ids,
                                       int64_t update_rows,
                                       int64_t cache_rows,
                                       int64_t value_width,
                                       int64_t cache_width,
                                       int64_t rope_head_dim) {
  const int64_t row = blockIdx.x;
  if (row >= update_rows) {
    return;
  }

  const int64_t slot = static_cast<int64_t>(slot_ids[row]);
  if (slot < 0 || slot >= cache_rows) {
    return;
  }

  const scalar_t* src = values + row * value_width;
  scalar_t* dst = cache + slot * cache_width;
  for (int64_t col = threadIdx.x; col < cache_width; col += blockDim.x) {
    const int64_t src_col =
        col < value_width ? col
                          : value_width - rope_head_dim + (col - value_width);
    dst[col] = src[src_col];
  }
}

template <typename index_t>
void dispatch_dsv4_scatter_flashmla_cache(const torch::Tensor& value_2d,
                                          torch::Tensor& cache_2d,
                                          const torch::Tensor& slots,
                                          int64_t update_rows,
                                          int64_t cache_rows,
                                          int64_t value_width,
                                          int64_t cache_width,
                                          int64_t rope_head_dim) {
  const dim3 grid(update_rows);
  const dim3 block(kScatterCacheBlockSize);
  DISPATCH_FLOATING_TYPES(
      value_2d.scalar_type(), "dsv4_scatter_flashmla_cache", [&] {
        dsv4_scatter_flashmla_cache_kernel<scalar_t, index_t>
            <<<grid, block, 0, current_dsv4_cache_stream()>>>(
                value_2d.data_ptr<scalar_t>(),
                cache_2d.data_ptr<scalar_t>(),
                slots.data_ptr<index_t>(),
                update_rows,
                cache_rows,
                value_width,
                cache_width,
                rope_head_dim);
      });
  check_musa_kernel_launch("dsv4 kernel");
  if (dsv4_musa_cache_scatter_sync_enabled()) {
    check_musa_runtime(musaStreamSynchronize(current_dsv4_cache_stream()));
  }
}

template <typename index_t, typename vec_t>
void launch_dsv4_scatter_cache_typed(const torch::Tensor& value_2d,
                                     torch::Tensor& cache_2d,
                                     const torch::Tensor& slots,
                                     int64_t update_rows,
                                     int64_t cache_rows,
                                     int64_t row_bytes) {
  const dim3 grid(update_rows);
  const dim3 block(kScatterCacheBlockSize);
  dsv4_scatter_cache_kernel<index_t, vec_t>
      <<<grid, block, 0, current_dsv4_cache_stream()>>>(
          reinterpret_cast<const char*>(value_2d.data_ptr()),
          reinterpret_cast<char*>(cache_2d.data_ptr()),
          slots.data_ptr<index_t>(),
          update_rows,
          cache_rows,
          row_bytes);
}

template <typename index_t>
void dispatch_dsv4_scatter_cache(const torch::Tensor& value_2d,
                                 torch::Tensor& cache_2d,
                                 const torch::Tensor& slots,
                                 int64_t update_rows,
                                 int64_t cache_rows,
                                 int64_t row_bytes) {
  const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(value_2d.data_ptr()) |
                           reinterpret_cast<uintptr_t>(cache_2d.data_ptr());
  if (row_bytes % 16 == 0 && (ptr_or & 0xF) == 0) {
    launch_dsv4_scatter_cache_typed<index_t, uint4>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  } else if (row_bytes % 4 == 0 && (ptr_or & 0x3) == 0) {
    launch_dsv4_scatter_cache_typed<index_t, uint32_t>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  } else if (row_bytes % 2 == 0 && (ptr_or & 0x1) == 0) {
    launch_dsv4_scatter_cache_typed<index_t, uint16_t>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  } else {
    launch_dsv4_scatter_cache_typed<index_t, uint8_t>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  }
  check_musa_kernel_launch("dsv4 kernel");
  if (dsv4_musa_cache_scatter_sync_enabled()) {
    check_musa_runtime(musaStreamSynchronize(current_dsv4_cache_stream()));
  }
}

#if !defined(USE_DCU)
template <typename scalar_t, typename index_t>
__global__ void __launch_bounds__(kModel1PackBlockSize, 1)
    dsv4_pack_model1_fp8_cache_kernel(const scalar_t* __restrict__ values,
                                      uint8_t* __restrict__ cache,
                                      const index_t* __restrict__ slot_ids,
                                      int64_t update_rows,
                                      int64_t num_blocks,
                                      int64_t block_size,
                                      int64_t page_stride_bytes) {
  const int64_t row = blockIdx.x;
  if (row >= update_rows) {
    return;
  }
  const int64_t slot = static_cast<int64_t>(slot_ids[row]);
  if (slot < 0 || slot >= num_blocks * block_size) {
    return;
  }

  const int64_t page = slot / block_size;
  const int64_t page_offset = slot % block_size;
  uint8_t* page_base = cache + page * page_stride_bytes;
  uint8_t* payload = page_base + page_offset * kModel1PayloadBytes;
  uint8_t* scales = page_base + block_size * kModel1PayloadBytes +
                    page_offset * kModel1ScaleBytes;
  const scalar_t* source = values + row * kModel1HeadDim;

  __shared__ int group_max_bits[kModel1NumScales];
  __shared__ float group_scales[kModel1NumScales];
  if (threadIdx.x < kModel1NumScales) {
    group_max_bits[threadIdx.x] = 0;
  }
  __syncthreads();

  for (int64_t col = threadIdx.x; col < kModel1NopeDim; col += blockDim.x) {
    const int64_t group = col / kModel1QuantGroup;
    const float value = fabsf(static_cast<float>(source[col]));
    atomicMax(&group_max_bits[group], __float_as_int(value));
  }
  __syncthreads();

  if (threadIdx.x < kModel1NumScales) {
    const float max_abs = __int_as_float(group_max_bits[threadIdx.x]);
    const float raw_scale = fmaxf(max_abs / 448.0f, 1.0e-4f);
    const float scale = exp2f(ceilf(log2f(raw_scale)));
    group_scales[threadIdx.x] = scale;
    scales[threadIdx.x] =
        static_cast<uint8_t>((__float_as_uint(scale) >> 23) & 0xffU);
  }
  if (threadIdx.x == kModel1NumScales) {
    scales[kModel1NumScales] = 0;
  }
  __syncthreads();

  for (int64_t col = threadIdx.x; col < kModel1NopeDim; col += blockDim.x) {
    const int64_t group = col / kModel1QuantGroup;
    float quantized = static_cast<float>(source[col]) / group_scales[group];
    quantized = fmaxf(-448.0f, fminf(quantized, 448.0f));
    payload[col] = static_cast<c10::Float8_e4m3fn>(quantized).x;
  }
  auto* rope = reinterpret_cast<scalar_t*>(payload + kModel1NopeDim);
  for (int64_t col = threadIdx.x; col < kModel1RopeDim; col += blockDim.x) {
    rope[col] = source[kModel1NopeDim + col];
  }
}

template <typename index_t>
void dispatch_dsv4_pack_model1_fp8_cache(const torch::Tensor& values,
                                         torch::Tensor& cache,
                                         const torch::Tensor& slots,
                                         int64_t update_rows,
                                         int64_t num_blocks,
                                         int64_t block_size,
                                         int64_t page_stride_bytes) {
  const dim3 grid(update_rows);
  const dim3 block(kModel1PackBlockSize);
  DISPATCH_FLOATING_TYPES(values.scalar_type(), "dsv4_pack_model1_fp8", [&] {
    dsv4_pack_model1_fp8_cache_kernel<scalar_t, index_t>
        <<<grid, block, 0, current_dsv4_cache_stream()>>>(
            values.data_ptr<scalar_t>(),
            cache.data_ptr<uint8_t>(),
            slots.data_ptr<index_t>(),
            update_rows,
            num_blocks,
            block_size,
            page_stride_bytes);
  });
  check_musa_kernel_launch("dsv4 kernel");
}
#endif

template <typename scalar_t, typename index_t>
__global__ void __launch_bounds__(kIndexerCacheBlockSize, 1)
    dsv4_indexer_cache_quant_scatter_kernel(
        const scalar_t* __restrict__ values,
        int8_t* __restrict__ cache,
        c10::Half* __restrict__ scale_cache,
        const index_t* __restrict__ slot_ids,
        int64_t update_rows,
        int64_t cache_rows,
        int64_t row_width) {
  const int64_t row = blockIdx.x;
  if (row >= update_rows) {
    return;
  }
  const int64_t slot = static_cast<int64_t>(slot_ids[row]);
  if (slot < 0 || slot >= cache_rows) {
    return;
  }

  __shared__ int max_abs_bits;
  __shared__ float row_scale;
  if (threadIdx.x == 0) {
    max_abs_bits = 0;
  }
  __syncthreads();

  const scalar_t* source = values + row * row_width;
  for (int64_t col = threadIdx.x; col < row_width; col += blockDim.x) {
    const float value = fabsf(static_cast<float>(source[col]));
    atomicMax(&max_abs_bits, __float_as_int(value));
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    const float max_abs = __int_as_float(max_abs_bits);
    row_scale = fmaxf(max_abs / 127.0f, 1.0e-6f);
    scale_cache[slot] = static_cast<c10::Half>(row_scale);
  }
  __syncthreads();

  int8_t* destination = cache + slot * row_width;
  for (int64_t col = threadIdx.x; col < row_width; col += blockDim.x) {
    float quantized = nearbyintf(static_cast<float>(source[col]) / row_scale);
    quantized = fmaxf(-127.0f, fminf(quantized, 127.0f));
    destination[col] = static_cast<int8_t>(quantized);
  }
}

template <typename scalar_t, typename block_index_t>
__global__ void __launch_bounds__(kIndexerCacheBlockSize, 1)
    dsv4_indexer_cache_gather_kernel(
        const int8_t* __restrict__ cache,
        const c10::Half* __restrict__ scale_cache,
        const block_index_t* __restrict__ block_table,
        scalar_t* __restrict__ output,
        int64_t sequence_index,
        int64_t gather_len,
        int64_t row_width,
        int64_t block_size,
        int64_t num_blocks,
        int64_t max_blocks_per_sequence) {
  const int64_t row = blockIdx.x;
  if (row >= gather_len) {
    return;
  }
  const int64_t logical_block = row / block_size;
  const int64_t block_offset = row % block_size;
  int64_t physical_block = static_cast<int64_t>(
      block_table[sequence_index * max_blocks_per_sequence + logical_block]);
  int64_t slot = physical_block * block_size + block_offset;
  if ((slot < 0 || slot >= num_blocks * block_size) && physical_block > 0) {
    slot = (physical_block - 1) * block_size + block_offset;
  }

  scalar_t* destination = output + row * row_width;
  if (slot < 0 || slot >= num_blocks * block_size) {
    for (int64_t col = threadIdx.x; col < row_width; col += blockDim.x) {
      destination[col] = scalar_t{};
    }
    return;
  }
  const float scale = static_cast<float>(scale_cache[slot]);
  const int8_t* source = cache + slot * row_width;
  for (int64_t col = threadIdx.x; col < row_width; col += blockDim.x) {
    destination[col] =
        static_cast<scalar_t>(static_cast<float>(source[col]) * scale);
  }
}

template <typename scalar_t, typename block_index_t>
__global__ void __launch_bounds__(1024, 1) dsv4_indexer_paged_score_warp_kernel(
    const scalar_t* __restrict__ query,
    const float* __restrict__ weights,
    const int8_t* __restrict__ cache,
    const c10::Half* __restrict__ scale_cache,
    const block_index_t* __restrict__ block_table,
    float* __restrict__ scores,
    int64_t sequence_index,
    int64_t kv_len,
    int64_t num_heads,
    int64_t head_dim,
    int64_t block_size,
    int64_t num_blocks,
    int64_t max_blocks_per_sequence,
    int64_t query_absolute_start,
    int64_t compress_ratio) {
  const int64_t key_index = blockIdx.x;
  if (key_index >= kv_len) {
    return;
  }
  const int64_t valid_count =
      min((query_absolute_start + 1) / compress_ratio, kv_len);
  if (key_index >= valid_count) {
    if (threadIdx.x == 0) {
      scores[key_index] = -CUDART_INF_F;
    }
    return;
  }

  const int64_t logical_block = key_index / block_size;
  const int64_t block_offset = key_index % block_size;
  int64_t physical_block = static_cast<int64_t>(
      block_table[sequence_index * max_blocks_per_sequence + logical_block]);
  int64_t slot = physical_block * block_size + block_offset;
  if ((slot < 0 || slot >= num_blocks * block_size) && physical_block > 0) {
    slot = (physical_block - 1) * block_size + block_offset;
  }
  if (slot < 0 || slot >= num_blocks * block_size) {
    if (threadIdx.x == 0) {
      scores[key_index] = -CUDART_INF_F;
    }
    return;
  }

  const int64_t warp = threadIdx.x / kMusaWarpSize;
  const int64_t lane = threadIdx.x % kMusaWarpSize;
  __shared__ float head_scores[32];
  if (warp < num_heads) {
    const float key_scale = static_cast<float>(scale_cache[slot]);
    const int8_t* key = cache + slot * head_dim;
    const scalar_t* query_head = query + warp * head_dim;
    float dot = 0.0f;
    for (int64_t dim = lane; dim < head_dim; dim += kMusaWarpSize) {
      const scalar_t key_value =
          static_cast<scalar_t>(static_cast<float>(key[dim]) * key_scale);
      dot +=
          static_cast<float>(query_head[dim]) * static_cast<float>(key_value);
    }
    for (int offset = kMusaWarpSize / 2; offset > 0; offset /= 2) {
      dot += __shfl_xor_sync(0xffffffffU, dot, offset);
    }
    if (lane == 0) {
      head_scores[warp] = fmaxf(dot, 0.0f) * weights[warp];
    }
  }
  __syncthreads();

  if (warp == 0) {
    float weighted_score = lane < num_heads ? head_scores[lane] : 0.0f;
    for (int offset = kMusaWarpSize / 2; offset > 0; offset /= 2) {
      weighted_score += __shfl_xor_sync(0xffffffffU, weighted_score, offset);
    }
    if (lane == 0) {
      scores[key_index] = weighted_score;
    }
  }
}

template <typename index_t>
void dispatch_dsv4_indexer_cache_quant_scatter(const torch::Tensor& values,
                                               torch::Tensor& cache,
                                               torch::Tensor& scale_cache,
                                               const torch::Tensor& slots,
                                               int64_t update_rows,
                                               int64_t cache_rows,
                                               int64_t row_width) {
  const dim3 grid(update_rows);
  const dim3 block(kIndexerCacheBlockSize);
  DISPATCH_FLOATING_TYPES(
      values.scalar_type(), "dsv4_indexer_quant_scatter", [&] {
        dsv4_indexer_cache_quant_scatter_kernel<scalar_t, index_t>
            <<<grid, block, 0, current_dsv4_cache_stream()>>>(
                values.data_ptr<scalar_t>(),
                cache.data_ptr<int8_t>(),
                scale_cache.data_ptr<c10::Half>(),
                slots.data_ptr<index_t>(),
                update_rows,
                cache_rows,
                row_width);
      });
  check_musa_kernel_launch("dsv4 kernel");
}

template <typename scalar_t>
void dispatch_dsv4_indexer_cache_gather(const torch::Tensor& cache,
                                        const torch::Tensor& scale_cache,
                                        const torch::Tensor& block_table,
                                        torch::Tensor& output,
                                        int64_t sequence_index,
                                        int64_t gather_len,
                                        int64_t row_width,
                                        int64_t block_size,
                                        int64_t num_blocks,
                                        int64_t max_blocks_per_sequence) {
  const dim3 grid(gather_len);
  const dim3 block(std::min<int64_t>(row_width, kIndexerCacheBlockSize));
  const musaStream_t stream = current_dsv4_cache_stream();
  if (block_table.scalar_type() == torch::kInt32) {
    dsv4_indexer_cache_gather_kernel<scalar_t, int32_t>
        <<<grid, block, 0, stream>>>(cache.data_ptr<int8_t>(),
                                     scale_cache.data_ptr<c10::Half>(),
                                     block_table.data_ptr<int32_t>(),
                                     output.data_ptr<scalar_t>(),
                                     sequence_index,
                                     gather_len,
                                     row_width,
                                     block_size,
                                     num_blocks,
                                     max_blocks_per_sequence);
  } else {
    dsv4_indexer_cache_gather_kernel<scalar_t, int64_t>
        <<<grid, block, 0, stream>>>(cache.data_ptr<int8_t>(),
                                     scale_cache.data_ptr<c10::Half>(),
                                     block_table.data_ptr<int64_t>(),
                                     output.data_ptr<scalar_t>(),
                                     sequence_index,
                                     gather_len,
                                     row_width,
                                     block_size,
                                     num_blocks,
                                     max_blocks_per_sequence);
  }
  check_musa_kernel_launch("dsv4 kernel");
}

template <typename scalar_t, typename block_index_t>
__global__ void __launch_bounds__(kIndexerCacheBlockSize, 1)
    dsv4_indexer_paged_score_kernel(
        const scalar_t* __restrict__ query,
        const float* __restrict__ weights,
        const int8_t* __restrict__ cache,
        const c10::Half* __restrict__ scale_cache,
        const block_index_t* __restrict__ block_table,
        float* __restrict__ scores,
        int64_t sequence_index,
        int64_t kv_len,
        int64_t num_heads,
        int64_t head_dim,
        int64_t block_size,
        int64_t num_blocks,
        int64_t max_blocks_per_sequence,
        int64_t query_absolute_start,
        int64_t compress_ratio) {
  const int64_t key_index = blockIdx.x;
  if (key_index >= kv_len) {
    return;
  }
  const int64_t valid_count =
      min((query_absolute_start + 1) / compress_ratio, kv_len);
  if (key_index >= valid_count) {
    if (threadIdx.x == 0) {
      scores[key_index] = -CUDART_INF_F;
    }
    return;
  }

  const int64_t logical_block = key_index / block_size;
  const int64_t block_offset = key_index % block_size;
  int64_t physical_block = static_cast<int64_t>(
      block_table[sequence_index * max_blocks_per_sequence + logical_block]);
  int64_t slot = physical_block * block_size + block_offset;
  if ((slot < 0 || slot >= num_blocks * block_size) && physical_block > 0) {
    slot = (physical_block - 1) * block_size + block_offset;
  }
  if (slot < 0 || slot >= num_blocks * block_size) {
    if (threadIdx.x == 0) {
      scores[key_index] = -CUDART_INF_F;
    }
    return;
  }

  __shared__ float reduction[kIndexerCacheBlockSize];
  __shared__ float weighted_score;
  if (threadIdx.x == 0) {
    weighted_score = 0.0f;
  }
  __syncthreads();

  const float key_scale = static_cast<float>(scale_cache[slot]);
  const int8_t* key = cache + slot * head_dim;
  for (int64_t head = 0; head < num_heads; ++head) {
    float dot = 0.0f;
    const scalar_t* query_head = query + head * head_dim;
    for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
      // Match the paged baseline: INT8 dequantization is rounded to the query
      // dtype before the FP32 dot product.
      const scalar_t key_value =
          static_cast<scalar_t>(static_cast<float>(key[dim]) * key_scale);
      dot +=
          static_cast<float>(query_head[dim]) * static_cast<float>(key_value);
    }
    reduction[threadIdx.x] = dot;
    __syncthreads();
    for (int64_t offset = blockDim.x / 2; offset > 0; offset >>= 1) {
      if (threadIdx.x < offset) {
        reduction[threadIdx.x] += reduction[threadIdx.x + offset];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      weighted_score += fmaxf(reduction[0], 0.0f) * weights[head];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    scores[key_index] = weighted_score;
  }
}

template <typename scalar_t>
void dispatch_dsv4_indexer_paged_score(const torch::Tensor& query,
                                       const torch::Tensor& weights,
                                       const torch::Tensor& cache,
                                       const torch::Tensor& scale_cache,
                                       const torch::Tensor& block_table,
                                       torch::Tensor& scores,
                                       int64_t sequence_index,
                                       int64_t kv_len,
                                       int64_t query_absolute_start,
                                       int64_t compress_ratio) {
  const dim3 grid(kv_len);
  const bool use_warp_score = dsv4_musa_indexer_warp_score_enabled() &&
                              query.size(1) > 0 && query.size(1) <= 32;
  const dim3 block(use_warp_score ? query.size(1) * kMusaWarpSize
                                  : kIndexerCacheBlockSize);
  const musaStream_t stream = current_dsv4_cache_stream();
  if (block_table.scalar_type() == torch::kInt32) {
    if (use_warp_score) {
      dsv4_indexer_paged_score_warp_kernel<scalar_t, int32_t>
          <<<grid, block, 0, stream>>>(query.data_ptr<scalar_t>(),
                                       weights.data_ptr<float>(),
                                       cache.data_ptr<int8_t>(),
                                       scale_cache.data_ptr<c10::Half>(),
                                       block_table.data_ptr<int32_t>(),
                                       scores.data_ptr<float>(),
                                       sequence_index,
                                       kv_len,
                                       query.size(1),
                                       query.size(2),
                                       cache.size(1),
                                       cache.size(0),
                                       block_table.size(1),
                                       query_absolute_start,
                                       compress_ratio);
    } else {
      dsv4_indexer_paged_score_kernel<scalar_t, int32_t>
          <<<grid, block, 0, stream>>>(query.data_ptr<scalar_t>(),
                                       weights.data_ptr<float>(),
                                       cache.data_ptr<int8_t>(),
                                       scale_cache.data_ptr<c10::Half>(),
                                       block_table.data_ptr<int32_t>(),
                                       scores.data_ptr<float>(),
                                       sequence_index,
                                       kv_len,
                                       query.size(1),
                                       query.size(2),
                                       cache.size(1),
                                       cache.size(0),
                                       block_table.size(1),
                                       query_absolute_start,
                                       compress_ratio);
    }
  } else {
    if (use_warp_score) {
      dsv4_indexer_paged_score_warp_kernel<scalar_t, int64_t>
          <<<grid, block, 0, stream>>>(query.data_ptr<scalar_t>(),
                                       weights.data_ptr<float>(),
                                       cache.data_ptr<int8_t>(),
                                       scale_cache.data_ptr<c10::Half>(),
                                       block_table.data_ptr<int64_t>(),
                                       scores.data_ptr<float>(),
                                       sequence_index,
                                       kv_len,
                                       query.size(1),
                                       query.size(2),
                                       cache.size(1),
                                       cache.size(0),
                                       block_table.size(1),
                                       query_absolute_start,
                                       compress_ratio);
    } else {
      dsv4_indexer_paged_score_kernel<scalar_t, int64_t>
          <<<grid, block, 0, stream>>>(query.data_ptr<scalar_t>(),
                                       weights.data_ptr<float>(),
                                       cache.data_ptr<int8_t>(),
                                       scale_cache.data_ptr<c10::Half>(),
                                       block_table.data_ptr<int64_t>(),
                                       scores.data_ptr<float>(),
                                       sequence_index,
                                       kv_len,
                                       query.size(1),
                                       query.size(2),
                                       cache.size(1),
                                       cache.size(0),
                                       block_table.size(1),
                                       query_absolute_start,
                                       compress_ratio);
    }
  }
  check_musa_kernel_launch("dsv4 kernel");
}

// Adapted from SGLang's MUSA fast_topk kernel. DSA uses the selected key set,
// so the radix path deliberately does not pay for sorting the final indices.
__device__ __forceinline__ uint32_t dsv4_float_order_key(float value) {
  const uint32_t bits = __float_as_uint(value);
  return (bits & 0x80000000U) != 0 ? ~bits : (bits | 0x80000000U);
}

// Long rows can put more than 4096 keys in one radix bucket. Scan that
// prefix directly instead of truncating a shared-memory candidate list.
// This keeps storage bounded and examines every key at every radix stage.
__device__ void dsv4_indexer_radix_topk_long(
    const float* __restrict__ scores,
    int32_t* __restrict__ indices,
    int32_t length,
    int32_t (*histograms)[kIndexerRadixBins + 128],
    int32_t* output_count,
    int32_t* threshold_bin,
    int32_t* last_remain) {
  const int32_t tid = threadIdx.x;
  int32_t remaining = kIndexerRadixTopk;
  uint32_t prefix = 0;
  uint32_t prefix_mask = 0;
  if (tid == 0) {
    *output_count = 0;
  }
  for (int32_t shift = 24; shift >= 0; shift -= 8) {
    if (tid <= kIndexerRadixBins) {
      histograms[0][tid] = 0;
    }
    __syncthreads();
    for (int32_t index = tid; index < length; index += blockDim.x) {
      const uint32_t key = dsv4_float_order_key(scores[index]);
      if ((key & prefix_mask) == prefix) {
        atomicAdd(&histograms[0][(key >> shift) & 0xffU], 1);
      }
    }
    __syncthreads();
#pragma unroll
    for (int32_t pass = 0; pass < 8; ++pass) {
      if (tid < kIndexerRadixBins) {
        const int32_t source = pass & 1;
        const int32_t offset = 1 << pass;
        int32_t value = histograms[source][tid];
        if (tid + offset < kIndexerRadixBins) {
          value += histograms[source][tid + offset];
        }
        histograms[source ^ 1][tid] = value;
      }
      __syncthreads();
    }
    if (tid < kIndexerRadixBins && histograms[0][tid] >= remaining &&
        histograms[0][tid + 1] < remaining) {
      *threshold_bin = tid;
    }
    __syncthreads();
    const int32_t threshold = *threshold_bin;
    remaining -= histograms[0][threshold + 1];
    for (int32_t index = tid; index < length; index += blockDim.x) {
      const uint32_t key = dsv4_float_order_key(scores[index]);
      if ((key & prefix_mask) == prefix &&
          static_cast<int32_t>((key >> shift) & 0xffU) > threshold) {
        indices[atomicAdd(output_count, 1)] = index;
      }
    }
    __syncthreads();
    prefix_mask |= uint32_t{0xff} << shift;
    prefix |= static_cast<uint32_t>(threshold) << shift;
  }
  // Only bit-identical scores remain. Keep exactly the remaining number;
  // all strictly higher scores have already been written before this phase.
  if (tid == 0) {
    *last_remain = remaining;
  }
  __syncthreads();
  for (int32_t index = tid; index < length; index += blockDim.x) {
    if (dsv4_float_order_key(scores[index]) == prefix) {
      const int32_t position = atomicAdd(last_remain, -1);
      if (position > 0) {
        indices[kIndexerRadixTopk - position] = index;
      }
    }
  }
}

__device__ void dsv4_indexer_radix_topk_device(const float* __restrict__ scores,
                                               int32_t* __restrict__ indices,
                                               int32_t length) {
  constexpr int32_t kCandidateCapacity =
      kIndexerRadixSmemBytes / (2 * sizeof(int32_t));
  __shared__ int32_t histogram_buffers[2][kIndexerRadixBins + 128];
  __shared__ int32_t output_count;
  __shared__ int32_t threshold_bin;
  __shared__ int32_t candidate_counts[2];
  __shared__ int32_t last_remain;
  if (length > kCandidateCapacity) {
    dsv4_indexer_radix_topk_long(scores, indices, length, histogram_buffers,
                               &output_count, &threshold_bin, &last_remain);
    return;
  }
  extern __shared__ int32_t candidate_storage[];
  int32_t* candidate_indices[2] = {candidate_storage,
                                   candidate_storage + kCandidateCapacity};

  const int32_t tid = threadIdx.x;
  int32_t remaining = kIndexerRadixTopk;
  int32_t* histogram = histogram_buffers[0];

  if (tid < kIndexerRadixBins + 1) {
    histogram[tid] = 0;
  }
  if (tid == 0) {
    output_count = 0;
    candidate_counts[0] = 0;
  }
  __syncthreads();

  for (int32_t index = tid; index < length; index += blockDim.x) {
    const int32_t bin =
        static_cast<int32_t>(dsv4_float_order_key(scores[index]) >> 24);
    atomicAdd(&histogram[bin], 1);
  }
  __syncthreads();

  auto suffix_sum = [&]() {
#pragma unroll
    for (int32_t pass = 0; pass < 8; ++pass) {
      if (tid < kIndexerRadixBins) {
        const int32_t offset = 1 << pass;
        const int32_t source = pass & 1;
        int32_t value = histogram_buffers[source][tid];
        if (tid < kIndexerRadixBins - offset) {
          value += histogram_buffers[source][tid + offset];
        }
        histogram_buffers[source ^ 1][tid] = value;
      }
      __syncthreads();
    }
  };

  suffix_sum();
  if (tid < kIndexerRadixBins && histogram[tid] > remaining &&
      histogram[tid + 1] <= remaining) {
    threshold_bin = tid;
  }
  __syncthreads();

  int32_t active_threshold = threshold_bin;
  remaining -= histogram[active_threshold + 1];
  if (remaining == 0) {
    for (int32_t index = tid; index < length; index += blockDim.x) {
      const int32_t bin =
          static_cast<int32_t>(dsv4_float_order_key(scores[index]) >> 24);
      if (bin > active_threshold) {
        indices[atomicAdd(&output_count, 1)] = index;
      }
    }
    return;
  }

  if (tid < kIndexerRadixBins + 1) {
    histogram[tid] = 0;
  }
  __syncthreads();
  for (int32_t index = tid; index < length; index += blockDim.x) {
    const uint32_t key = dsv4_float_order_key(scores[index]);
    const int32_t bin = static_cast<int32_t>(key >> 24);
    if (bin > active_threshold) {
      indices[atomicAdd(&output_count, 1)] = index;
    } else if (bin == active_threshold) {
      const int32_t position = atomicAdd(&candidate_counts[0], 1);
      if (position < kCandidateCapacity) {
        candidate_indices[0][position] = index;
        atomicAdd(&histogram[(key >> 16) & 0xffU], 1);
      }
    }
  }
  __syncthreads();

#pragma unroll
  for (int32_t round = 0; round < 3; ++round) {
    const int32_t read_buffer = round & 1;
    const int32_t write_buffer = read_buffer ^ 1;
    const int32_t input_count =
        min(candidate_counts[read_buffer], kCandidateCapacity);

    suffix_sum();
    if (tid < kIndexerRadixBins && histogram[tid] > remaining &&
        histogram[tid + 1] <= remaining) {
      threshold_bin = tid;
      candidate_counts[write_buffer] = 0;
      last_remain = remaining - histogram[tid + 1];
    }
    __syncthreads();

    active_threshold = threshold_bin;
    remaining -= histogram[active_threshold + 1];
    const int32_t shift = 16 - round * 8;
    if (remaining == 0) {
      for (int32_t i = tid; i < input_count; i += blockDim.x) {
        const int32_t index = candidate_indices[read_buffer][i];
        const int32_t bin = static_cast<int32_t>(
            (dsv4_float_order_key(scores[index]) >> shift) & 0xffU);
        if (bin > active_threshold) {
          indices[atomicAdd(&output_count, 1)] = index;
        }
      }
      return;
    }

    if (round < 2 && tid < kIndexerRadixBins + 1) {
      histogram[tid] = 0;
    }
    __syncthreads();
    for (int32_t i = tid; i < input_count; i += blockDim.x) {
      const int32_t index = candidate_indices[read_buffer][i];
      const uint32_t key = dsv4_float_order_key(scores[index]);
      const int32_t bin = static_cast<int32_t>((key >> shift) & 0xffU);
      if (bin > active_threshold) {
        indices[atomicAdd(&output_count, 1)] = index;
      } else if (bin == active_threshold) {
        if (round == 2) {
          const int32_t position = atomicAdd(&last_remain, -1);
          if (position > 0) {
            indices[kIndexerRadixTopk - position] = index;
          }
        } else {
          const int32_t position =
              atomicAdd(&candidate_counts[write_buffer], 1);
          if (position < kCandidateCapacity) {
            candidate_indices[write_buffer][position] = index;
            atomicAdd(&histogram[(key >> (shift - 8)) & 0xffU], 1);
          }
        }
      }
    }
    __syncthreads();
  }
}

template <typename block_index_t>
__device__ int32_t
dsv4_map_logical_to_physical(int64_t logical,
                             const block_index_t* __restrict__ block_table,
                             int64_t sequence_index,
                             int64_t max_blocks_per_sequence,
                             int64_t block_size);

template <typename scalar_t,
          typename block_index_t,
          typename mate_compressed_index_t,
          typename mate_swa_index_t,
          int32_t kStage = 0>
__global__ void __launch_bounds__(kIndexerRadixThreads, 1)
    dsv4_indexer_paged_score_fused_radix_kernel(
        const scalar_t* __restrict__ query,
        const float* __restrict__ weights,
        const int8_t* __restrict__ cache,
        const c10::Half* __restrict__ scale_cache,
        const block_index_t* __restrict__ block_table,
        float* __restrict__ scores,
        int32_t* __restrict__ indices,
        int32_t* __restrict__ completion_counter,
        int64_t sequence_index,
        int64_t valid_count,
        const int32_t* __restrict__ dynamic_kv_len,
        int64_t num_heads,
        int64_t head_dim,
        int64_t block_size,
        int64_t num_blocks,
        int64_t max_blocks_per_sequence,
        const mate_compressed_index_t* __restrict__ mate_compressed_block_table,
        const mate_swa_index_t* __restrict__ mate_swa_block_table,
        int32_t* __restrict__ mate_physical_indices,
        int32_t* __restrict__ mate_extra_physical_indices,
        int64_t mate_main_count,
        int64_t mate_extra_count,
        int64_t mate_kv_len,
        int64_t mate_window_size,
        int64_t mate_block_size,
        int64_t mate_compressed_max_blocks,
        int64_t mate_swa_max_blocks,
        int64_t mate_sequence_index,
        int64_t query_rows_per_sequence,
        int64_t sequence_count) {
  // Each grid-y plane owns one causal query and an independent completion
  // counter. Keep scoring/reduction order inside a query identical to q1.
  const int64_t query_row = blockIdx.y;
  const int64_t sequence_row = sequence_count > 1
                                   ? query_row / query_rows_per_sequence
                                   : mate_sequence_index;
  query += query_row * num_heads * head_dim;
  weights += query_row * num_heads;
  scores += query_row * valid_count;
  indices += query_row * kIndexerRadixTopk;
  completion_counter += query_row;
  if (dynamic_kv_len != nullptr) {
    dynamic_kv_len += query_row;
  }
  if (mate_physical_indices != nullptr) {
    mate_physical_indices += query_row * mate_main_count;
  }
  if (mate_extra_physical_indices != nullptr) {
    mate_extra_physical_indices += query_row * mate_extra_count;
  }
  // A 1024-thread MUSA block has 32 warps, while TP8/EP1 MODEL1 exposes 64
  // indexer heads. Let each warp visit multiple heads and keep the full head
  // reduction in bounds.
  __shared__ float head_scores[kIndexerMaxHeads];
  const int32_t warp = threadIdx.x / kMusaWarpSize;
  const int32_t lane = threadIdx.x % kMusaWarpSize;
  const int32_t warps_per_block = blockDim.x / kMusaWarpSize;
  const int64_t runtime_valid_count =
      dynamic_kv_len == nullptr
          ? valid_count
          : min(valid_count,
                max(static_cast<int64_t>(dynamic_kv_len[0]) / 4,
                    int64_t{0}));
  const int64_t runtime_mate_kv_len =
      dynamic_kv_len == nullptr
          ? mate_kv_len
          : max(static_cast<int64_t>(dynamic_kv_len[0]), int64_t{0});

  if constexpr (kStage != 2) {
  for (int64_t key_index = blockIdx.x;
       runtime_valid_count > kIndexerRadixTopk && key_index < runtime_valid_count;
       key_index += gridDim.x) {
    const int64_t logical_block = key_index / block_size;
    const int64_t block_offset = key_index % block_size;
    int64_t physical_block = static_cast<int64_t>(
        block_table[sequence_row * max_blocks_per_sequence + logical_block]);
    int64_t slot = physical_block * block_size + block_offset;
    if ((slot < 0 || slot >= num_blocks * block_size) && physical_block > 0) {
      slot = (physical_block - 1) * block_size + block_offset;
    }
    if (slot < 0 || slot >= num_blocks * block_size) {
      if (threadIdx.x == 0) {
        scores[key_index] = -CUDART_INF_F;
      }
      __syncthreads();
      continue;
    }

    const float key_scale = static_cast<float>(scale_cache[slot]);
    const int8_t* key = cache + slot * head_dim;
    for (int64_t head = warp; head < num_heads; head += warps_per_block) {
      float dot = 0.0f;
      const scalar_t* query_head = query + head * head_dim;
      for (int64_t dim = lane; dim < head_dim; dim += kMusaWarpSize) {
        const scalar_t key_value =
            static_cast<scalar_t>(static_cast<float>(key[dim]) * key_scale);
        dot +=
            static_cast<float>(query_head[dim]) * static_cast<float>(key_value);
      }
      for (int32_t offset = kMusaWarpSize / 2; offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(0xffffffffU, dot, offset);
      }
      if (lane == 0) {
        head_scores[head] = fmaxf(dot, 0.0f) * weights[head];
      }
    }
    __syncthreads();
    if (warp == 0) {
      float weighted_score = 0.0f;
      for (int64_t head = lane; head < num_heads; head += kMusaWarpSize) {
        weighted_score += head_scores[head];
      }
      for (int32_t offset = kMusaWarpSize / 2; offset > 0; offset >>= 1) {
        weighted_score += __shfl_xor_sync(0xffffffffU, weighted_score, offset);
      }
      if (lane == 0) {
        scores[key_index] = weighted_score;
      }
    }
    __syncthreads();
  }
  }
  if constexpr (kStage == 1) {
    // A separate launch performs TopK, so score CTAs do not reserve radix
    // candidate storage and do not need a completion counter or grid fence.
    return;
  }

  // Publish this block's score writes before announcing completion. The last
  // block performs radix TopK in-place, avoiding a cooperative grid barrier
  // and a second kernel launch.
  __shared__ int32_t is_last_block;
  if (threadIdx.x == 0) {
    if constexpr (kStage == 2) {
      is_last_block = 1;
    } else {
      __threadfence();
      is_last_block =
          atomicAdd(completion_counter, 1) == static_cast<int32_t>(gridDim.x - 1);
    }
  }
  __syncthreads();
  if (is_last_block != 0) {
    if (runtime_valid_count <= kIndexerRadixTopk) {
      // Preserve the exact eager all-valid shortcut, including padding. This
      // branch is evaluated on device on EVERY replay, not at capture time.
      for (int64_t i = threadIdx.x; i < kIndexerRadixTopk; i += blockDim.x) {
        indices[i] = i < runtime_valid_count ? static_cast<int32_t>(i) : -1;
      }
    } else {
      dsv4_indexer_radix_topk_device(
          scores, indices, static_cast<int32_t>(runtime_valid_count));
    }
    if (mate_physical_indices != nullptr &&
        mate_extra_physical_indices != nullptr) {
      // Keep logical-to-physical mapping in the score/TopK launch for the
      // hot C4 decode path. Other variants retain the prepare fallback.
      __syncthreads();
      for (int64_t index = threadIdx.x; index < mate_main_count;
           index += blockDim.x) {
        mate_physical_indices[index] =
            dsv4_map_logical_to_physical<mate_compressed_index_t>(
                static_cast<int64_t>(indices[index]),
                mate_compressed_block_table,
                sequence_row,
                mate_compressed_max_blocks,
                mate_block_size);
      }
      for (int64_t index = threadIdx.x; index < mate_extra_count;
           index += blockDim.x) {
        const int64_t row_extra_len =
            min(min(int64_t{128}, mate_window_size), runtime_mate_kv_len);
        const int64_t logical =
            index < row_extra_len
                ? runtime_mate_kv_len - row_extra_len + index
                : -1;
        mate_extra_physical_indices[index] =
            dsv4_map_logical_to_physical<mate_swa_index_t>(logical,
                                                           mate_swa_block_table,
                                                           sequence_row,
                                                           mate_swa_max_blocks,
                                                           mate_block_size);
      }
    }
  }
}

template <typename scalar_t,
          typename block_index_t,
          typename mate_compressed_index_t,
          typename mate_swa_index_t>
bool dispatch_dsv4_indexer_paged_score_fused_radix(
    const torch::Tensor& query,
    const torch::Tensor& weights,
    const torch::Tensor& cache,
    const torch::Tensor& scale_cache,
    const torch::Tensor& block_table,
    torch::Tensor& scores,
    torch::Tensor& indices,
    torch::Tensor& completion_counter,
    int64_t sequence_index,
    int64_t valid_count,
    const torch::Tensor& dynamic_kv_len,
    const torch::Tensor& mate_compressed_block_table,
    const torch::Tensor& mate_swa_block_table,
    const torch::Tensor& mate_physical_indices,
    const torch::Tensor& mate_extra_physical_indices,
    int64_t mate_kv_len,
    int64_t mate_window_size,
    int64_t mate_block_size,
    int64_t mate_sequence_index,
    int64_t query_rows_per_sequence,
    int64_t sequence_count) {
  if (query.size(1) > kIndexerMaxHeads) {
    return false;
  }
  musaDeviceProp properties{};
  const musaError_t properties_status =
      musaGetDeviceProperties(&properties, query.device().index());
  if (properties_status != musaSuccess) {
    musaGetLastError();
    return false;
  }

  // The score phase assigns at least one warp per head when possible. For more
  // than 32 heads, the kernel loops each warp over additional heads.
  int32_t launch_threads = static_cast<int32_t>(std::min<int64_t>(
      kIndexerRadixThreads,
      std::max<int64_t>(kIndexerRadixBins, query.size(1) * kMusaWarpSize)));
  const char* threads_env = std::getenv("XLLM_DSV4_INDEXER_THREADS");
  if (threads_env != nullptr) {
    const std::string requested(threads_env);
    CHECK(requested == "512" || requested == "1024")
        << "Indexer threads must be 512 or 1024 (radix uses 257 histogram entries)";
    launch_threads = requested == "512" ? 512 : 1024;
  }
  int32_t blocks_per_sm = 0;
  const musaError_t occupancy_status =
      musaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm,
          dsv4_indexer_paged_score_fused_radix_kernel<scalar_t,
                                                      block_index_t,
                                                      mate_compressed_index_t,
                                                      mate_swa_index_t>,
          launch_threads,
          kIndexerRadixSmemBytes);
  if (occupancy_status != musaSuccess || blocks_per_sm <= 0) {
    musaGetLastError();
    return false;
  }
  int64_t grid_blocks =
      std::max<int64_t>(1,
                        std::min<int64_t>(valid_count,
                                          static_cast<int64_t>(blocks_per_sm) *
                                              properties.multiProcessorCount));
  const char* grid_blocks_env = std::getenv("XLLM_DSV4_INDEXER_GRID_BLOCKS");
  if (grid_blocks_env != nullptr) {
    const std::string requested(grid_blocks_env);
    CHECK(requested == "256" || requested == "512" || requested == "1024" ||
          requested == "2048" || requested == "4096")
        << "Indexer grid blocks must be 256, 512, 1024, 2048 or 4096";
    grid_blocks = std::min<int64_t>(valid_count, std::stoll(requested));
  }

  const scalar_t* query_ptr = query.data_ptr<scalar_t>();
  const float* weights_ptr = weights.data_ptr<float>();
  const int8_t* cache_ptr = cache.data_ptr<int8_t>();
  const c10::Half* scale_ptr = scale_cache.data_ptr<c10::Half>();
  const block_index_t* block_table_ptr = block_table.data_ptr<block_index_t>();
  float* scores_ptr = scores.data_ptr<float>();
  int32_t* indices_ptr = indices.data_ptr<int32_t>();
  int32_t* completion_counter_ptr = completion_counter.data_ptr<int32_t>();
  const bool mate_mapping_enabled =
      mate_compressed_block_table.defined() && mate_swa_block_table.defined() &&
      mate_physical_indices.defined() && mate_extra_physical_indices.defined();
  const mate_compressed_index_t* mate_compressed_block_table_ptr =
      mate_mapping_enabled
          ? mate_compressed_block_table.data_ptr<mate_compressed_index_t>()
          : nullptr;
  const mate_swa_index_t* mate_swa_block_table_ptr =
      mate_mapping_enabled ? mate_swa_block_table.data_ptr<mate_swa_index_t>()
                           : nullptr;
  int32_t* mate_physical_indices_ptr =
      mate_mapping_enabled ? mate_physical_indices.data_ptr<int32_t>()
                           : nullptr;
  int32_t* mate_extra_physical_indices_ptr =
      mate_mapping_enabled ? mate_extra_physical_indices.data_ptr<int32_t>()
                           : nullptr;
  int64_t num_heads = query.size(1);
  int64_t head_dim = query.size(2);
  int64_t block_size = cache.size(1);
  int64_t num_blocks = cache.size(0);
  int64_t max_blocks_per_sequence = block_table.size(1);
  const int32_t* dynamic_kv_len_ptr =
      dynamic_kv_len.defined() ? dynamic_kv_len.data_ptr<int32_t>() : nullptr;
  auto launch_stage = [&](auto stage_tag, int64_t blocks, int32_t threads,
                          int32_t shared_bytes) {
  constexpr int32_t kStage = decltype(stage_tag)::value;
  dsv4_indexer_paged_score_fused_radix_kernel<scalar_t,
                                              block_index_t,
                                              mate_compressed_index_t,
                                              mate_swa_index_t, kStage>
      <<<dim3(static_cast<unsigned int>(blocks),
              static_cast<unsigned int>(query.size(0))),
         dim3(static_cast<unsigned int>(threads)),
         shared_bytes,
         current_dsv4_cache_stream()>>>(
          query_ptr,
          weights_ptr,
          cache_ptr,
          scale_ptr,
          block_table_ptr,
          scores_ptr,
          indices_ptr,
          completion_counter_ptr,
          sequence_index,
          valid_count,
          dynamic_kv_len_ptr,
          num_heads,
          head_dim,
          block_size,
          num_blocks,
          max_blocks_per_sequence,
          mate_compressed_block_table_ptr,
          mate_swa_block_table_ptr,
          mate_physical_indices_ptr,
          mate_extra_physical_indices_ptr,
          mate_mapping_enabled ? mate_physical_indices.numel() / query.size(0)
                               : int64_t{0},
          mate_mapping_enabled ? mate_extra_physical_indices.numel() / query.size(0)
                               : int64_t{0},
          mate_kv_len,
          mate_window_size,
          mate_block_size,
          mate_mapping_enabled ? mate_compressed_block_table.size(1)
                               : int64_t{0},
          mate_mapping_enabled ? mate_swa_block_table.size(1) : int64_t{0},
          mate_sequence_index,
          query_rows_per_sequence,
          sequence_count);
  };
  const char* split_env = std::getenv("XLLM_DSV4_INDEXER_SPLIT_SCORE_TOPK");
  if (split_env != nullptr && std::string(split_env) == "1") {
    int32_t score_threads = 256;
    const char* score_threads_env = std::getenv("XLLM_DSV4_INDEXER_SCORE_THREADS");
    if (score_threads_env != nullptr) {
      const std::string requested(score_threads_env);
      CHECK(requested == "64" || requested == "128" || requested == "256" ||
            requested == "512") << "Unsupported Indexer scoring CTA size";
      score_threads = std::stoi(requested);
    }
    // Split scoring has a strided key loop too. Limit launch size without
    // changing score-buffer capacity or the device causal KV length. Unlike
    // reducing valid_count at capture, this still visits future keys on replay.
    int64_t score_blocks = valid_count;
    const char* score_blocks_env =
        std::getenv("XLLM_DSV4_INDEXER_SCORE_BLOCKS");
    if (score_blocks_env != nullptr) {
      const std::string requested(score_blocks_env);
      CHECK(requested == "128" || requested == "256" || requested == "512" ||
            requested == "1024" || requested == "2048" || requested == "4096")
          << "Unsupported split Indexer score grid size";
      score_blocks = std::min<int64_t>(valid_count, std::stoll(requested));
    }
    launch_stage(std::integral_constant<int32_t, 1>{}, score_blocks,
                 score_threads, /*shared_bytes=*/0);
    launch_stage(std::integral_constant<int32_t, 2>{}, /*blocks=*/1,
                 kIndexerRadixThreads, kIndexerRadixSmemBytes);
  } else {
    launch_stage(std::integral_constant<int32_t, 0>{}, grid_blocks,
                 launch_threads, kIndexerRadixSmemBytes);
  }
  const musaError_t launch_status = musaGetLastError();
  if (launch_status != musaSuccess) {
    musaGetLastError();
    return false;
  }
  return true;
}

template <typename scalar_t, typename block_index_t>
bool dispatch_dsv4_indexer_paged_score_fused_radix_mate_types(
    const torch::Tensor& query,
    const torch::Tensor& weights,
    const torch::Tensor& cache,
    const torch::Tensor& scale_cache,
    const torch::Tensor& block_table,
    torch::Tensor& scores,
    torch::Tensor& indices,
    torch::Tensor& completion_counter,
    int64_t sequence_index,
    int64_t valid_count,
    const torch::Tensor& dynamic_kv_len,
    const torch::Tensor& mate_compressed_block_table,
    const torch::Tensor& mate_swa_block_table,
    const torch::Tensor& mate_physical_indices,
    const torch::Tensor& mate_extra_physical_indices,
    int64_t mate_kv_len,
    int64_t mate_window_size,
    int64_t mate_block_size,
    int64_t mate_sequence_index,
    int64_t query_rows_per_sequence,
    int64_t sequence_count) {
  if (!mate_compressed_block_table.defined()) {
    return dispatch_dsv4_indexer_paged_score_fused_radix<scalar_t,
                                                         block_index_t,
                                                         int32_t,
                                                         int32_t>(
        query,
        weights,
        cache,
        scale_cache,
        block_table,
        scores,
        indices,
        completion_counter,
        sequence_index,
        valid_count,
        dynamic_kv_len,
        mate_compressed_block_table,
        mate_swa_block_table,
        mate_physical_indices,
        mate_extra_physical_indices,
        mate_kv_len,
        mate_window_size,
        mate_block_size,
        mate_sequence_index,
        query_rows_per_sequence,
        sequence_count);
  }
#define DISPATCH_DSV4_INDEXER_MATE_TYPES(COMPRESSED_T, SWA_T)         \
  return dispatch_dsv4_indexer_paged_score_fused_radix<scalar_t,      \
                                                       block_index_t, \
                                                       COMPRESSED_T,  \
                                                       SWA_T>(        \
      query,                                                          \
      weights,                                                        \
      cache,                                                          \
      scale_cache,                                                    \
      block_table,                                                    \
      scores,                                                         \
      indices,                                                        \
      completion_counter,                                             \
      sequence_index,                                                 \
      valid_count,                                                    \
      dynamic_kv_len,                                                 \
      mate_compressed_block_table,                                    \
      mate_swa_block_table,                                           \
      mate_physical_indices,                                          \
      mate_extra_physical_indices,                                    \
      mate_kv_len,                                                    \
      mate_window_size,                                               \
      mate_block_size,                                                \
      mate_sequence_index,                                            \
      query_rows_per_sequence,                                        \
      sequence_count)
  if (mate_compressed_block_table.scalar_type() == torch::kInt32) {
    if (mate_swa_block_table.scalar_type() == torch::kInt32) {
      DISPATCH_DSV4_INDEXER_MATE_TYPES(int32_t, int32_t);
    }
    DISPATCH_DSV4_INDEXER_MATE_TYPES(int32_t, int64_t);
  }
  if (mate_swa_block_table.scalar_type() == torch::kInt32) {
    DISPATCH_DSV4_INDEXER_MATE_TYPES(int64_t, int32_t);
  }
  DISPATCH_DSV4_INDEXER_MATE_TYPES(int64_t, int64_t);
#undef DISPATCH_DSV4_INDEXER_MATE_TYPES
}

__global__ void __launch_bounds__(kIndexerRadixThreads, 1)
    dsv4_indexer_radix_topk_kernel(const float* __restrict__ scores,
                                   int32_t* __restrict__ indices,
                                   int32_t length) {
  dsv4_indexer_radix_topk_device(scores, indices, length);
}

__global__ void __launch_bounds__(kIndexerCacheBlockSize, 1)
    dsv4_indexer_all_valid_kernel(int32_t* __restrict__ indices,
                                  int64_t selected_count,
                                  int64_t topk) {
  for (int64_t index = threadIdx.x; index < topk; index += blockDim.x) {
    indices[index] = index < selected_count ? static_cast<int32_t>(index) : -1;
  }
}

void dispatch_dsv4_indexer_radix_topk(const torch::Tensor& scores,
                                      torch::Tensor& indices,
                                      int64_t valid_count) {
  CHECK_EQ(indices.numel(), kIndexerRadixTopk);
  CHECK_GT(valid_count, kIndexerRadixTopk);
  const musaStream_t stream = current_dsv4_cache_stream();
  dsv4_indexer_radix_topk_kernel<<<1,
                                   kIndexerRadixThreads,
                                   kIndexerRadixSmemBytes,
                                   stream>>>(scores.data_ptr<float>(),
                                             indices.data_ptr<int32_t>(),
                                             static_cast<int32_t>(valid_count));
  check_musa_kernel_launch("dsv4 kernel");
}

template <typename scalar_t, typename block_index_t>
__global__ void __launch_bounds__(kIndexerCacheBlockSize, 1)
    dsv4_indexer_paged_score_topk_kernel(
        const scalar_t* __restrict__ query,
        const float* __restrict__ weights,
        const int8_t* __restrict__ cache,
        const c10::Half* __restrict__ scale_cache,
        const block_index_t* __restrict__ block_table,
        float* __restrict__ topk_values,
        int32_t* __restrict__ topk_indices,
        int32_t* __restrict__ topk_lock,
        int64_t sequence_index,
        int64_t valid_count,
        int64_t selected_count,
        int64_t num_heads,
        int64_t head_dim,
        int64_t block_size,
        int64_t num_blocks,
        int64_t max_blocks_per_sequence) {
  const int64_t key_index = blockIdx.x;
  if (key_index >= valid_count) {
    return;
  }
  const int64_t logical_block = key_index / block_size;
  const int64_t block_offset = key_index % block_size;
  int64_t physical_block = static_cast<int64_t>(
      block_table[sequence_index * max_blocks_per_sequence + logical_block]);
  int64_t slot = physical_block * block_size + block_offset;
  if ((slot < 0 || slot >= num_blocks * block_size) && physical_block > 0) {
    slot = (physical_block - 1) * block_size + block_offset;
  }
  if (slot < 0 || slot >= num_blocks * block_size) {
    return;
  }

  __shared__ float reduction[kIndexerCacheBlockSize];
  __shared__ float weighted_score;
  if (threadIdx.x == 0) {
    weighted_score = 0.0f;
  }
  __syncthreads();
  const float key_scale = static_cast<float>(scale_cache[slot]);
  const int8_t* key = cache + slot * head_dim;
  for (int64_t head = 0; head < num_heads; ++head) {
    float dot = 0.0f;
    const scalar_t* query_head = query + head * head_dim;
    for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
      const scalar_t key_value =
          static_cast<scalar_t>(static_cast<float>(key[dim]) * key_scale);
      dot +=
          static_cast<float>(query_head[dim]) * static_cast<float>(key_value);
    }
    reduction[threadIdx.x] = dot;
    __syncthreads();
    for (int64_t offset = blockDim.x / 2; offset > 0; offset >>= 1) {
      if (threadIdx.x < offset) {
        reduction[threadIdx.x] += reduction[threadIdx.x + offset];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      weighted_score += fmaxf(reduction[0], 0.0f) * weights[head];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    while (atomicCAS(topk_lock, 0, 1) != 0) {
    }
    float candidate_value = weighted_score;
    int32_t candidate_index = static_cast<int32_t>(key_index);
    for (int64_t position = 0; position < selected_count; ++position) {
      const int32_t current_index = topk_indices[position];
      const float current_value =
          current_index >= 0 ? topk_values[position] : -CUDART_INF_F;
      const bool candidate_is_better =
          current_index < 0 || candidate_value > current_value ||
          (candidate_value == current_value && candidate_index < current_index);
      if (candidate_is_better) {
        topk_values[position] = candidate_value;
        topk_indices[position] = candidate_index;
        candidate_value = current_value;
        candidate_index = current_index;
        if (candidate_index < 0) {
          break;
        }
      }
    }
    __threadfence();
    atomicExch(topk_lock, 0);
  }
}

struct Dsv4IndexerSingleTopkWorkspace {
  int64_t topk = 0;
  int64_t score_capacity = 0;
  int64_t air_workspace_capacity = 0;
  c10::DeviceIndex device = -1;
  torch::Tensor values;
  torch::Tensor lock;
  torch::Tensor scores;
  torch::Tensor air_workspace;
};

Dsv4IndexerSingleTopkWorkspace& dsv4_indexer_single_topk_workspace(
    const torch::Tensor& query,
    int64_t topk,
    int64_t score_count = 0,
    int64_t air_workspace_bytes = 0) {
  thread_local Dsv4IndexerSingleTopkWorkspace scalar_workspace;
  // Batched Graphs retain these addresses. Do not let scalar calls or another
  // capacity bucket resize/free their score or completion-counter buffers.
  thread_local std::unordered_map<std::string, Dsv4IndexerSingleTopkWorkspace>
      batched_workspaces;
  const std::string batch_key = std::to_string(query.device().index()) + ":" +
                                std::to_string(query.size(0)) + ":" +
                                std::to_string(score_count);
  auto& workspace = query.size(0) == 1 ? scalar_workspace
                                     : batched_workspaces[batch_key];
  const bool device_changed = workspace.device != query.device().index();
  if (workspace.topk < topk || device_changed) {
    workspace.topk = topk;
    workspace.device = query.device().index();
    workspace.values =
        torch::empty({topk}, query.options().dtype(torch::kFloat32));
    workspace.lock =
        torch::empty({query.size(0)}, query.options().dtype(torch::kInt32));
  }
  if (workspace.score_capacity < score_count || device_changed) {
    workspace.score_capacity = score_count;
    workspace.scores =
        torch::empty({query.size(0) * score_count},
                     query.options().dtype(torch::kFloat32));
  }
  if (workspace.air_workspace_capacity < air_workspace_bytes ||
      device_changed) {
    workspace.air_workspace_capacity = air_workspace_bytes;
    workspace.air_workspace = torch::empty(
        {air_workspace_bytes}, query.options().dtype(torch::kUInt8));
  }
  return workspace;
}

template <typename scalar_t>
void dispatch_dsv4_indexer_paged_score_topk(const torch::Tensor& query,
                                            const torch::Tensor& weights,
                                            const torch::Tensor& cache,
                                            const torch::Tensor& scale_cache,
                                            const torch::Tensor& block_table,
                                            torch::Tensor& topk_values,
                                            torch::Tensor& topk_indices,
                                            torch::Tensor& topk_lock,
                                            int64_t sequence_index,
                                            int64_t valid_count,
                                            int64_t selected_count) {
  const dim3 grid(valid_count);
  const dim3 block(kIndexerCacheBlockSize);
  const musaStream_t stream = current_dsv4_cache_stream();
  if (block_table.scalar_type() == torch::kInt32) {
    dsv4_indexer_paged_score_topk_kernel<scalar_t, int32_t>
        <<<grid, block, 0, stream>>>(query.data_ptr<scalar_t>(),
                                     weights.data_ptr<float>(),
                                     cache.data_ptr<int8_t>(),
                                     scale_cache.data_ptr<c10::Half>(),
                                     block_table.data_ptr<int32_t>(),
                                     topk_values.data_ptr<float>(),
                                     topk_indices.data_ptr<int32_t>(),
                                     topk_lock.data_ptr<int32_t>(),
                                     sequence_index,
                                     valid_count,
                                     selected_count,
                                     query.size(1),
                                     query.size(2),
                                     cache.size(1),
                                     cache.size(0),
                                     block_table.size(1));
  } else {
    dsv4_indexer_paged_score_topk_kernel<scalar_t, int64_t>
        <<<grid, block, 0, stream>>>(query.data_ptr<scalar_t>(),
                                     weights.data_ptr<float>(),
                                     cache.data_ptr<int8_t>(),
                                     scale_cache.data_ptr<c10::Half>(),
                                     block_table.data_ptr<int64_t>(),
                                     topk_values.data_ptr<float>(),
                                     topk_indices.data_ptr<int32_t>(),
                                     topk_lock.data_ptr<int32_t>(),
                                     sequence_index,
                                     valid_count,
                                     selected_count,
                                     query.size(1),
                                     query.size(2),
                                     cache.size(1),
                                     cache.size(0),
                                     block_table.size(1));
  }
  check_musa_kernel_launch("dsv4 kernel");
}

template <typename block_index_t>
__global__ void __launch_bounds__(kLogicalToPhysicalBlockSize, 1)
    dsv4_logical_to_physical_topk_kernel(
        const int32_t* __restrict__ logical_indices,
        const block_index_t* __restrict__ block_table,
        int32_t* __restrict__ physical_indices,
        int64_t num_indices,
        int64_t sequence_index,
        int64_t max_blocks_per_sequence,
        int64_t block_size) {
  for (int64_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < num_indices;
       index += blockDim.x * gridDim.x) {
    const int64_t logical = static_cast<int64_t>(logical_indices[index]);
    if (logical < 0) {
      physical_indices[index] = -1;
      continue;
    }
    const int64_t logical_block = logical / block_size;
    if (logical_block >= max_blocks_per_sequence) {
      physical_indices[index] = -1;
      continue;
    }
    const int64_t physical_block = static_cast<int64_t>(
        block_table[sequence_index * max_blocks_per_sequence + logical_block]);
    const int64_t physical = physical_block * block_size + logical % block_size;
    physical_indices[index] = physical_block < 0 || physical > INT32_MAX
                                  ? -1
                                  : static_cast<int32_t>(physical);
  }
}

template <typename block_index_t>
__device__ int32_t
dsv4_map_logical_to_physical(int64_t logical,
                             const block_index_t* __restrict__ block_table,
                             int64_t sequence_index,
                             int64_t max_blocks_per_sequence,
                             int64_t block_size) {
  if (logical < 0) {
    return -1;
  }
  const int64_t logical_block = logical / block_size;
  if (logical_block >= max_blocks_per_sequence) {
    return -1;
  }
  const int64_t physical_block = static_cast<int64_t>(
      block_table[sequence_index * max_blocks_per_sequence + logical_block]);
  const int64_t physical = physical_block * block_size + logical % block_size;
  return physical_block < 0 || physical > INT32_MAX
             ? -1
             : static_cast<int32_t>(physical);
}

template <typename compressed_index_t, typename swa_index_t>
__global__ void __launch_bounds__(kLogicalToPhysicalBlockSize, 1)
    dsv4_prepare_mate_dsa_indices_kernel(
        const int32_t* __restrict__ logical_indices,
        const compressed_index_t* __restrict__ compressed_block_table,
        const swa_index_t* __restrict__ swa_block_table,
        int32_t* __restrict__ physical_indices,
        int32_t* __restrict__ extra_physical_indices,
        int64_t num_main_indices,
        int64_t num_extra_indices,
        int64_t num_query_rows,
        int64_t sequence_index,
        int64_t compressed_max_blocks,
        int64_t swa_max_blocks,
        int64_t kv_len,
        int64_t window_size,
        int64_t block_size) {
  const int64_t total_indices = num_main_indices + num_extra_indices;
  for (int64_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < total_indices;
       index += blockDim.x * gridDim.x) {
    if (index < num_main_indices) {
      physical_indices[index] =
          dsv4_map_logical_to_physical<compressed_index_t>(
              static_cast<int64_t>(logical_indices[index]),
              compressed_block_table,
              sequence_index,
              compressed_max_blocks,
              block_size);
      continue;
    }
    const int64_t extra_index = index - num_main_indices;
    const int64_t query_row = extra_index / 128;
    const int64_t extra_column = extra_index % 128;
    // Compact speculative verification stores current+proposal rows in one
    // query range.  kv_len is the final visible length, while an earlier
    // query row must not read the SWA entries belonging to a later proposal.
    // Build each row's physical tail directly on device so the Mate MODEL1
    // batch ABI can be used without a host metadata copy.
    const int64_t row_kv_len =
        max(kv_len - (num_query_rows - 1 - query_row), int64_t{0});
    const int64_t row_extra_len =
        min(min(int64_t{128}, window_size), row_kv_len);
    const int64_t logical = extra_column < row_extra_len
                                ? row_kv_len - row_extra_len + extra_column
                                : -1;
    extra_physical_indices[extra_index] =
        dsv4_map_logical_to_physical<swa_index_t>(logical,
                                                  swa_block_table,
                                                  sequence_index,
                                                  swa_max_blocks,
                                                  block_size);
  }
}

template <typename index_t, bool kBatched = false>
__global__ void dsv4_c128_mate_indices_kernel(
    const int32_t* lengths, const index_t* compressed_table,
    const index_t* swa_table, int32_t* logical, int32_t* physical,
    int32_t* extra, int64_t block_size, int64_t compressed_columns,
    int64_t swa_columns, int64_t main_capacity, int64_t query_width) {
  const int64_t row = blockIdx.x;
  const int64_t sequence = kBatched ? row / query_width : 0;
  const int64_t length = max(static_cast<int64_t>(lengths[row]), int64_t{0});
  const int64_t compressed_rows = min(length / 128, main_capacity);
  const int64_t extra_rows = min(length, int64_t{128});
  for (int64_t column = threadIdx.x; column < main_capacity; column += blockDim.x) {
    const int64_t logical_row = column < compressed_rows ? column : -1;
    logical[row * main_capacity + column] = static_cast<int32_t>(logical_row);
    physical[row * main_capacity + column] = dsv4_map_logical_to_physical(
        logical_row, compressed_table, sequence,
        compressed_columns, block_size);
  }
  for (int64_t column = threadIdx.x; column < 128; column += blockDim.x) {
    const int64_t logical_row = column < extra_rows ? length - extra_rows + column : -1;
    extra[row * 128 + column] = dsv4_map_logical_to_physical(
        logical_row, swa_table, sequence, swa_columns, block_size);
  }
}

__global__ void dsv4_mate_causal_lengths_kernel(
    const int32_t* lengths, int32_t* main, int32_t* extra,
    int64_t rows, int64_t ratio, int64_t topk, int64_t window) {
  const int64_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows) {
    const int64_t length = max(static_cast<int64_t>(lengths[row]), int64_t{0});
    main[row] = static_cast<int32_t>(min(length / ratio, topk));
    extra[row] = static_cast<int32_t>(min(length, window));
  }
}

template <typename scalar_t, typename index_t>
__global__ void __launch_bounds__(kGatherCacheBlockSize, 1)
    dsv4_gather_cache_kernel(const scalar_t* __restrict__ cache,
                             const index_t* __restrict__ block_table,
                             scalar_t* __restrict__ output,
                             int64_t sequence_index,
                             int64_t gather_len,
                             int64_t row_width,
                             int64_t block_size,
                             int64_t num_blocks,
                             int64_t max_blocks_per_seq) {
  const int64_t row = blockIdx.x;
  if (row >= gather_len) {
    return;
  }

  const int64_t table_idx = row / block_size;
  const int64_t block_offset = row % block_size;
  if (table_idx >= max_blocks_per_seq) {
    return;
  }

  int64_t block_id = static_cast<int64_t>(
      block_table[sequence_index * max_blocks_per_seq + table_idx]);
  int64_t flat = block_id * block_size + block_offset;
  if ((flat < 0 || flat >= num_blocks * block_size) && block_id > 0) {
    flat = (block_id - 1) * block_size + block_offset;
  }

  scalar_t* dst = output + row * row_width;
  if (flat < 0 || flat >= num_blocks * block_size) {
    for (int64_t col = threadIdx.x; col < row_width; col += blockDim.x) {
      dst[col] = scalar_t{};
    }
    return;
  }

  const scalar_t* src = cache + flat * row_width;
  for (int64_t col = threadIdx.x; col < row_width; col += blockDim.x) {
    dst[col] = src[col];
  }
}

template <typename scalar_t>
void dispatch_dsv4_gather_cache(const torch::Tensor& cache_2d,
                                const torch::Tensor& block_table,
                                torch::Tensor& output,
                                int64_t sequence_index,
                                int64_t gather_len,
                                int64_t row_width,
                                int64_t block_size,
                                int64_t num_blocks,
                                int64_t max_blocks_per_seq) {
  const musaStream_t stream = current_dsv4_cache_stream();
  dim3 grid(gather_len);
  dim3 block(std::min<int64_t>(row_width, kGatherCacheBlockSize));
  if (block_table.scalar_type() == torch::kInt32) {
    dsv4_gather_cache_kernel<scalar_t, int32_t>
        <<<grid, block, 0, stream>>>(cache_2d.data_ptr<scalar_t>(),
                                     block_table.data_ptr<int32_t>(),
                                     output.data_ptr<scalar_t>(),
                                     sequence_index,
                                     gather_len,
                                     row_width,
                                     block_size,
                                     num_blocks,
                                     max_blocks_per_seq);
    check_musa_kernel_launch("dsv4 kernel");
    if (dsv4_musa_cache_gather_sync_enabled()) {
      check_musa_runtime(musaStreamSynchronize(stream));
    }
    return;
  }
  dsv4_gather_cache_kernel<scalar_t, int64_t>
      <<<grid, block, 0, stream>>>(cache_2d.data_ptr<scalar_t>(),
                                   block_table.data_ptr<int64_t>(),
                                   output.data_ptr<scalar_t>(),
                                   sequence_index,
                                   gather_len,
                                   row_width,
                                   block_size,
                                   num_blocks,
                                   max_blocks_per_seq);
  check_musa_kernel_launch("dsv4 kernel");
  if (dsv4_musa_cache_gather_sync_enabled()) {
    check_musa_runtime(musaStreamSynchronize(stream));
  }
}

template <typename scalar_t>
__global__ void __launch_bounds__(kHcPreCombineBlockSize, 1)
    dsv4_hc_pre_combine_kernel(const scalar_t* __restrict__ x_hc,
                               const float* __restrict__ pre,
                               scalar_t* __restrict__ output,
                               int64_t num_tokens,
                               int64_t hc_mult,
                               int64_t hidden_size) {
  const int64_t token = blockIdx.x;
  const int64_t hidden = blockIdx.y * blockDim.x + threadIdx.x;
  if (token >= num_tokens || hidden >= hidden_size) {
    return;
  }

  float acc = 0.0f;
  const int64_t x_base = token * hc_mult * hidden_size + hidden;
  const int64_t pre_base = token * hc_mult;
  for (int64_t i = 0; i < hc_mult; ++i) {
    acc +=
        static_cast<float>(x_hc[x_base + i * hidden_size]) * pre[pre_base + i];
  }
  output[token * hidden_size + hidden] = static_cast<scalar_t>(acc);
}

template <typename scalar_t>
__global__ void __launch_bounds__(kHcPreCombineBlockSize, 1)
    dsv4_hc_post_kernel(const scalar_t* __restrict__ x,
                        const scalar_t* __restrict__ residual,
                        const float* __restrict__ post,
                        const float* __restrict__ comb,
                        scalar_t* __restrict__ output,
                        int64_t hc_mult,
                        int64_t hidden_size) {
  const int64_t stream = blockIdx.x;
  const int64_t hidden = blockIdx.y * blockDim.x + threadIdx.x;
  if (hidden >= hidden_size) {
    return;
  }

  const int64_t token = stream / hc_mult;
  const int64_t output_stream = stream % hc_mult;
  // HC pre emits comb[token, input_stream, output_stream]. The residual
  // contraction is over the INPUT axis; using its row here applies the
  // transpose of the model's mixer once the HC lanes are no longer equal.
  const int64_t comb_base = token * hc_mult * hc_mult + output_stream;
  const int64_t residual_base = token * hc_mult * hidden_size + hidden;
  float value = 0.0f;
  for (int64_t input_stream = 0; input_stream < hc_mult; ++input_stream) {
    value += comb[comb_base + input_stream * hc_mult] *
             static_cast<float>(
                 residual[residual_base + input_stream * hidden_size]);
  }
  value += static_cast<float>(x[token * hidden_size + hidden]) *
           post[token * hc_mult + output_stream];
  output[stream * hidden_size + hidden] = static_cast<scalar_t>(value);
}

// SGLang's MUSA MHC post maps one CTA to one token/hidden tile and computes
// all four hyper-connection outputs together.  The former mapping launched a
// CTA for every output stream and reloaded x plus all four residual streams
// four times.  Sharing those values here cuts the 313x4x16384 prefill grid by
// 8x (80128 -> 10016 CTAs) and reduces the BF16 input traffic by about 4x.
__global__ void __launch_bounds__(128)
    dsv4_hc_post_2d_h4_vec4_bf16_kernel(const c10::BFloat16* __restrict__ x,
                                        const c10::BFloat16* __restrict__ residual,
                                        const float* __restrict__ post,
                                        const float* __restrict__ comb,
                                        c10::BFloat16* __restrict__ output,
                                        int64_t hidden_size) {
  __shared__ float s_post[4];
  __shared__ float s_comb[16];
  const int64_t token = blockIdx.x;
  if (threadIdx.x < 4) s_post[threadIdx.x] = post[token * 4 + threadIdx.x];
  if (threadIdx.x < 16) s_comb[threadIdx.x] = comb[token * 16 + threadIdx.x];
  __syncthreads();

  const int64_t vec_h = hidden_size >> 2;
  const int64_t vh = blockIdx.y * 128 + threadIdx.x;
  if (vh >= vec_h) return;

  union U2BF4 {
    uint2 v;
    c10::BFloat16 b[4];
  };
  const uint2* xv = reinterpret_cast<const uint2*>(x);
  const uint2* rv = reinterpret_cast<const uint2*>(residual);
  uint2* ov = reinterpret_cast<uint2*>(output);

  U2BF4 ux, ur0, ur1, ur2, ur3;
  ux.v = xv[token * vec_h + vh];
  const int64_t rbase = token * 4 * vec_h + vh;
  ur0.v = rv[rbase];
  ur1.v = rv[rbase + vec_h];
  ur2.v = rv[rbase + 2 * vec_h];
  ur3.v = rv[rbase + 3 * vec_h];

  const float p0 = s_post[0], p1 = s_post[1], p2 = s_post[2], p3 = s_post[3];
  const float c00 = s_comb[0],  c01 = s_comb[1],  c02 = s_comb[2],  c03 = s_comb[3];
  const float c10 = s_comb[4],  c11 = s_comb[5],  c12 = s_comb[6],  c13 = s_comb[7];
  const float c20 = s_comb[8],  c21 = s_comb[9],  c22 = s_comb[10], c23 = s_comb[11];
  const float c30 = s_comb[12], c31 = s_comb[13], c32 = s_comb[14], c33 = s_comb[15];

  U2BF4 uo0, uo1, uo2, uo3;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float xf = static_cast<float>(ux.b[i]);
    const float f0 = static_cast<float>(ur0.b[i]);
    const float f1 = static_cast<float>(ur1.b[i]);
    const float f2 = static_cast<float>(ur2.b[i]);
    const float f3 = static_cast<float>(ur3.b[i]);
    uo0.b[i] = static_cast<c10::BFloat16>(c00 * f0 + c10 * f1 + c20 * f2 + c30 * f3 + xf * p0);
    uo1.b[i] = static_cast<c10::BFloat16>(c01 * f0 + c11 * f1 + c21 * f2 + c31 * f3 + xf * p1);
    uo2.b[i] = static_cast<c10::BFloat16>(c02 * f0 + c12 * f1 + c22 * f2 + c32 * f3 + xf * p2);
    uo3.b[i] = static_cast<c10::BFloat16>(c03 * f0 + c13 * f1 + c23 * f2 + c33 * f3 + xf * p3);
  }
  ov[rbase] = uo0.v;
  ov[rbase + vec_h] = uo1.v;
  ov[rbase + 2 * vec_h] = uo2.v;
  ov[rbase + 3 * vec_h] = uo3.v;
}

template <typename scalar_t>
__global__ void __launch_bounds__(kHcPost2DBlockSize, 1)
    dsv4_hc_post_2d_h4_kernel(const scalar_t* __restrict__ x,
                              const scalar_t* __restrict__ residual,
                              const float* __restrict__ post,
                              const float* __restrict__ comb,
                              scalar_t* __restrict__ output,
                              int64_t hidden_size) {
  __shared__ float shared_post[4];
  __shared__ float shared_comb[16];

  const int64_t token = blockIdx.x;
  if (threadIdx.x < 4) {
    shared_post[threadIdx.x] = post[token * 4 + threadIdx.x];
  }
  if (threadIdx.x < 16) {
    shared_comb[threadIdx.x] = comb[token * 16 + threadIdx.x];
  }
  __syncthreads();

  const int64_t hidden_begin = blockIdx.y * kHcPost2DHiddenTile;
  const int64_t token_residual_base = token * 4 * hidden_size;
  const int64_t token_output_base = token * 4 * hidden_size;
  for (int64_t hidden_offset = threadIdx.x; hidden_offset < kHcPost2DHiddenTile;
       hidden_offset += blockDim.x) {
    const int64_t hidden = hidden_begin + hidden_offset;
    if (hidden >= hidden_size) {
      continue;
    }

    const float x_value = static_cast<float>(x[token * hidden_size + hidden]);
    float residual_values[4];
#pragma unroll
    for (int64_t input_stream = 0; input_stream < 4; ++input_stream) {
      residual_values[input_stream] = static_cast<float>(
          residual[token_residual_base + input_stream * hidden_size + hidden]);
    }

#pragma unroll
    for (int64_t output_stream = 0; output_stream < 4; ++output_stream) {
      float value = 0.0f;
#pragma unroll
      for (int64_t input_stream = 0; input_stream < 4; ++input_stream) {
        value += shared_comb[input_stream * 4 + output_stream] *
                 residual_values[input_stream];
      }
      value += x_value * shared_post[output_stream];
      output[token_output_base + output_stream * hidden_size + hidden] =
          static_cast<scalar_t>(value);
    }
  }
}

// The 4x4 coefficients stay in registers. Warp shuffles preserve the old
// row/column addition order without a CTA barrier at every normalization.
__global__ void hc_metadata_warp_kernel(const float* mixes,
                                        const float* scale,
                                        const float* base,
                                        float* pre,
                                        float* post,
                                        float* comb,
                                        int64_t iterations,
                                        float eps) {
  const int32_t lane = threadIdx.x;
  const int64_t token = blockIdx.x;
  const float* input = mixes + token * 24;
  float row[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (lane < 4) {
    const float pre_value = input[lane] * scale[0] + base[lane];
    const float post_value = input[4 + lane] * scale[1] + base[4 + lane];
    pre[token * 4 + lane] = 1.0f / (1.0f + expf(-pre_value)) + eps;
    post[token * 4 + lane] = 2.0f / (1.0f + expf(-post_value));
    const int32_t offset = 8 + lane * 4;
    float maximum = -INFINITY;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      maximum =
          fmaxf(maximum, input[offset + col] * scale[2] + base[offset + col]);
    }
    float sum = 0.0f;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] =
          expf(input[offset + col] * scale[2] + base[offset + col] - maximum);
      sum += row[col];
    }
    const float reciprocal = 1.0f / sum;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] = row[col] * reciprocal + eps;
    }
  }
  // All 32 lanes execute each shuffle; only lanes 0..3 own matrix rows.
  // Preserve the original row-0, row-1, row-2, row-3 addition order.
#pragma unroll
  for (int32_t col = 0; col < 4; ++col) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t source = 0; source < 4; ++source) {
      sum += __shfl_sync(0xffffffffu, row[col], source, 32);
    }
    row[col] *= 1.0f / (sum + eps);
  }
  for (int64_t iteration = 1; iteration < iterations; ++iteration) {
    float sum = 0.0f;
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      sum += row[col];
    }
    const float reciprocal = 1.0f / (sum + eps);
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      row[col] *= reciprocal;
    }
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      float column_sum = 0.0f;
#pragma unroll
      for (int32_t source = 0; source < 4; ++source) {
        column_sum += __shfl_sync(0xffffffffu, row[col], source, 32);
      }
      row[col] *= 1.0f / (column_sum + eps);
    }
  }
  if (lane < 4) {
#pragma unroll
    for (int32_t col = 0; col < 4; ++col) {
      comb[token * 16 + lane * 4 + col] = row[col];
    }
  }
}

__global__ void __launch_bounds__(kHcMetadataBlockSize, 1)
    dsv4_hc_pre_metadata_kernel(const float* __restrict__ mixes,
                                const float* __restrict__ hc_scale,
                                const float* __restrict__ hc_base,
                                float* __restrict__ pre,
                                float* __restrict__ post,
                                float* __restrict__ comb,
                                int64_t hc_mult,
                                int64_t sinkhorn_iters,
                                float eps) {
  __shared__ float matrix[kHcMaxMult * kHcMaxMult];
  const int64_t token = blockIdx.x;
  const int64_t tid = threadIdx.x;
  const int64_t coeffs_per_token = (2 + hc_mult) * hc_mult;
  const float* token_mixes = mixes + token * coeffs_per_token;
  float* token_pre = pre + token * hc_mult;
  float* token_post = post + token * hc_mult;
  float* token_comb = comb + token * hc_mult * hc_mult;

  if (tid < hc_mult) {
    const float pre_value = token_mixes[tid] * hc_scale[0] + hc_base[tid];
    const float post_value =
        token_mixes[hc_mult + tid] * hc_scale[1] + hc_base[hc_mult + tid];
    token_pre[tid] = 1.0f / (1.0f + expf(-pre_value)) + eps;
    token_post[tid] = 2.0f / (1.0f + expf(-post_value));

    const int64_t row_offset = tid * hc_mult;
    const int64_t mix_offset = 2 * hc_mult + row_offset;
    float max_value = -INFINITY;
    for (int64_t col = 0; col < hc_mult; ++col) {
      max_value = fmaxf(max_value,
                        token_mixes[mix_offset + col] * hc_scale[2] +
                            hc_base[mix_offset + col]);
    }
    float row_sum = 0.0f;
    for (int64_t col = 0; col < hc_mult; ++col) {
      const float value = expf(token_mixes[mix_offset + col] * hc_scale[2] +
                               hc_base[mix_offset + col] - max_value);
      matrix[row_offset + col] = value;
      row_sum += value;
    }
    const float inv_sum = 1.0f / row_sum;
    for (int64_t col = 0; col < hc_mult; ++col) {
      matrix[row_offset + col] = matrix[row_offset + col] * inv_sum + eps;
    }
  }
  __syncthreads();

  if (tid < hc_mult) {
    float col_sum = 0.0f;
    for (int64_t row = 0; row < hc_mult; ++row) {
      col_sum += matrix[row * hc_mult + tid];
    }
    const float inv_sum = 1.0f / (col_sum + eps);
    for (int64_t row = 0; row < hc_mult; ++row) {
      matrix[row * hc_mult + tid] *= inv_sum;
    }
  }
  __syncthreads();

  for (int64_t iter = 1; iter < sinkhorn_iters; ++iter) {
    if (tid < hc_mult) {
      const int64_t row_offset = tid * hc_mult;
      float row_sum = 0.0f;
      for (int64_t col = 0; col < hc_mult; ++col) {
        row_sum += matrix[row_offset + col];
      }
      const float inv_sum = 1.0f / (row_sum + eps);
      for (int64_t col = 0; col < hc_mult; ++col) {
        matrix[row_offset + col] *= inv_sum;
      }
    }
    __syncthreads();
    if (tid < hc_mult) {
      float col_sum = 0.0f;
      for (int64_t row = 0; row < hc_mult; ++row) {
        col_sum += matrix[row * hc_mult + tid];
      }
      const float inv_sum = 1.0f / (col_sum + eps);
      for (int64_t row = 0; row < hc_mult; ++row) {
        matrix[row * hc_mult + tid] *= inv_sum;
      }
    }
    __syncthreads();
  }

  for (int64_t idx = tid; idx < hc_mult * hc_mult; idx += blockDim.x) {
    token_comb[idx] = matrix[idx];
  }
}

union Bf16x8Vec {
  uint4 v;
  c10::BFloat16 b[8];
};

__global__ void __launch_bounds__(256)
    dsv4_hc_pre_combine_vec8_bf16_kernel(const c10::BFloat16* __restrict__ x_hc,
                                         const float* __restrict__ pre,
                                         c10::BFloat16* __restrict__ output,
                                         int64_t vec_hidden) {
  const int64_t token = blockIdx.x;
  const float p0 = pre[token * 4 + 0];
  const float p1 = pre[token * 4 + 1];
  const float p2 = pre[token * 4 + 2];
  const float p3 = pre[token * 4 + 3];
  const uint4* base =
      reinterpret_cast<const uint4*>(x_hc) + token * 4 * vec_hidden;
  uint4* out_v = reinterpret_cast<uint4*>(output) + token * vec_hidden;
  for (int64_t vh = threadIdx.x; vh < vec_hidden; vh += blockDim.x) {
    Bf16x8Vec r0, r1, r2, r3, ov;
    r0.v = base[0 * vec_hidden + vh];
    r1.v = base[1 * vec_hidden + vh];
    r2.v = base[2 * vec_hidden + vh];
    r3.v = base[3 * vec_hidden + vh];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float acc = static_cast<float>(r0.b[j]) * p0 +
                        static_cast<float>(r1.b[j]) * p1 +
                        static_cast<float>(r2.b[j]) * p2 +
                        static_cast<float>(r3.b[j]) * p3;
      ov.b[j] = static_cast<c10::BFloat16>(acc);
    }
    out_v[vh] = ov.v;
  }
}

__global__ void __launch_bounds__(256)
    dsv4_hc_post_2d_h4_vec8_bf16_kernel(
        const c10::BFloat16* __restrict__ x,
        const c10::BFloat16* __restrict__ residual,
        const float* __restrict__ post,
        const float* __restrict__ comb,
        c10::BFloat16* __restrict__ output,
        int64_t vec_hidden) {
  __shared__ float sp[4];
  __shared__ float sc[16];
  const int64_t token = blockIdx.x;
  if (threadIdx.x < 4) sp[threadIdx.x] = post[token * 4 + threadIdx.x];
  if (threadIdx.x < 16) sc[threadIdx.x] = comb[token * 16 + threadIdx.x];
  __syncthreads();

  const uint4* x_v = reinterpret_cast<const uint4*>(x) + token * vec_hidden;
  const uint4* r_base =
      reinterpret_cast<const uint4*>(residual) + token * 4 * vec_hidden;
  uint4* o_base =
      reinterpret_cast<uint4*>(output) + token * 4 * vec_hidden;
  for (int64_t vh = threadIdx.x; vh < vec_hidden; vh += blockDim.x) {
    Bf16x8Vec xv, r0, r1, r2, r3;
    xv.v = x_v[vh];
    r0.v = r_base[0 * vec_hidden + vh];
    r1.v = r_base[1 * vec_hidden + vh];
    r2.v = r_base[2 * vec_hidden + vh];
    r3.v = r_base[3 * vec_hidden + vh];
#pragma unroll
    for (int os = 0; os < 4; ++os) {
      const float c0 = sc[0 * 4 + os];
      const float c1 = sc[1 * 4 + os];
      const float c2 = sc[2 * 4 + os];
      const float c3 = sc[3 * 4 + os];
      const float po = sp[os];
      Bf16x8Vec ov;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float v = c0 * static_cast<float>(r0.b[j]) +
                        c1 * static_cast<float>(r1.b[j]) +
                        c2 * static_cast<float>(r2.b[j]) +
                        c3 * static_cast<float>(r3.b[j]) +
                        static_cast<float>(xv.b[j]) * po;
        ov.b[j] = static_cast<c10::BFloat16>(v);
      }
      o_base[os * vec_hidden + vh] = ov.v;
    }
  }
}

template <typename scalar_t>
void dispatch_dsv4_hc_pre_combine(const torch::Tensor& x_hc,
                                  const torch::Tensor& pre,
                                  torch::Tensor& output,
                                  int64_t num_tokens,
                                  int64_t hc_mult,
                                  int64_t hidden_size) {
  if constexpr (std::is_same_v<scalar_t, c10::BFloat16>) {
    if (num_tokens >= 16 && hc_mult == 4 && (hidden_size & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(x_hc.data_ptr()) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(output.data_ptr()) & 15) == 0) {
      dsv4_hc_pre_combine_vec8_bf16_kernel
          <<<static_cast<uint32_t>(num_tokens),
             256,
             0,
             current_dsv4_cache_stream()>>>(
              x_hc.data_ptr<c10::BFloat16>(),
              pre.data_ptr<float>(),
              output.data_ptr<c10::BFloat16>(),
              hidden_size >> 3);
      return;
    }
  }
  dim3 grid(
      num_tokens,
      (hidden_size + kHcPreCombineBlockSize - 1) / kHcPreCombineBlockSize);
  dim3 block(kHcPreCombineBlockSize);
  dsv4_hc_pre_combine_kernel<scalar_t>
      <<<grid, block, 0, current_dsv4_cache_stream()>>>(
          x_hc.data_ptr<scalar_t>(),
          pre.data_ptr<float>(),
          output.data_ptr<scalar_t>(),
          num_tokens,
          hc_mult,
          hidden_size);
}

}  // namespace

torch::Tensor deepseek_v4_gather_cache(
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    const std::optional<torch::Tensor>& output) {
  CHECK(cache.defined() && block_table.defined())
      << "deepseek_v4_gather_cache expects cache and block_table.";
  CHECK_GT(kv_len, 0) << "deepseek_v4_gather_cache expects positive kv_len.";
  CHECK_GE(cache.dim(), 3)
      << "DeepSeek-V4 gather cache expects [blocks, block_size, ..., dim].";
  CHECK_EQ(block_table.dim(), 2)
      << "DeepSeek-V4 gather cache expects block_table [batch, max_blocks].";
  CHECK_GE(sequence_index, 0);
  CHECK_LT(sequence_index, block_table.size(0));
  CHECK(block_table.scalar_type() == torch::kInt32 ||
        block_table.scalar_type() == torch::kInt64)
      << "DeepSeek-V4 gather cache expects int32/int64 block_table.";
  CHECK(cache.is_contiguous())
      << "DeepSeek-V4 gather cache expects contiguous cache.";
  CHECK(block_table.is_contiguous())
      << "DeepSeek-V4 gather cache expects contiguous block_table.";

  const int64_t block_size = cache.size(1);
  const int64_t num_blocks = cache.size(0);
  const int64_t max_blocks_per_seq = block_table.size(1);
  const int64_t gather_len =
      std::min<int64_t>(kv_len, max_blocks_per_seq * block_size);
  CHECK_GT(gather_len, 0);

  auto cache_2d = cache.view({num_blocks * block_size, -1});
  const int64_t row_width = cache_2d.size(1);
  torch::Tensor out = output.has_value() ? output.value()
                                         : torch::empty({gather_len, row_width},
                                                        cache.options());
  CHECK(out.defined());
  CHECK_EQ(out.dim(), 2);
  CHECK_EQ(out.size(0), gather_len);
  CHECK_EQ(out.size(1), row_width);
  CHECK_EQ(out.scalar_type(), cache.scalar_type());
  CHECK(out.is_contiguous())
      << "DeepSeek-V4 gather cache output must be contiguous.";

  DISPATCH_FLOATING_TYPES(cache.scalar_type(), "dsv4_gather_cache", [&] {
    dispatch_dsv4_gather_cache<scalar_t>(cache_2d,
                                         block_table,
                                         out,
                                         sequence_index,
                                         gather_len,
                                         row_width,
                                         block_size,
                                         num_blocks,
                                         max_blocks_per_seq);
  });
  return out;
}

void deepseek_v4_scatter_single_cache_native(const torch::Tensor& cache,
                                             const torch::Tensor& slot,
                                             const torch::Tensor& value) {
  CHECK(cache.defined() && slot.defined() && value.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(cache.device(), value.device());
  CHECK_EQ(cache.device(), slot.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(value.scalar_type(), cache.scalar_type());
  CHECK_EQ(slot.scalar_type(), torch::kInt64);
  CHECK(cache.is_contiguous() && slot.is_contiguous() && value.is_contiguous());
  CHECK_GE(cache.dim(), 2);
  CHECK_EQ(value.dim(), 2);
  CHECK_EQ(value.size(0), 1);
  CHECK_EQ(slot.numel(), 1);
  const int64_t width = cache.size(-1);
  CHECK_GT(width, 0);
  CHECK_EQ(value.size(1), width);
  const int64_t row_bytes = width * cache.element_size();
  CHECK_EQ(row_bytes % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(value.data_ptr()) % 16, 0);
  torch::DeviceGuard guard(cache.device());
  // V4's eager wrapper intentionally uses the CUDA compatibility stream. V4.1
  // producers/consumers use native MUSA streams, so select that stream here
  // without changing V4's established ordering or adding a host synchronize.
  dsv4_scatter_cache_kernel<int64_t, uint4>
      <<<1,
         kScatterCacheBlockSize,
         0,
         c10::musa::getCurrentMUSAStream().stream()>>>(
          reinterpret_cast<const char*>(value.data_ptr()),
          reinterpret_cast<char*>(cache.data_ptr()),
          slot.data_ptr<int64_t>(),
          /*update_rows=*/1,
          cache.numel() / width,
          row_bytes);
  check_musa_kernel_launch("dsv4 native single-row cache scatter");
}

void deepseek_v41_scatter_small_cache_native(const torch::Tensor& cache,
                                             const torch::Tensor& slots,
                                             const torch::Tensor& values) {
  CHECK(cache.defined() && slots.defined() && values.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(cache.device(), values.device());
  CHECK_EQ(cache.device(), slots.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(values.scalar_type(), cache.scalar_type());
  CHECK(slots.scalar_type() == torch::kInt32 ||
        slots.scalar_type() == torch::kInt64);
  CHECK(cache.is_contiguous() && slots.is_contiguous() &&
        values.is_contiguous());
  CHECK(!cache.is_alias_of(values) && !cache.is_alias_of(slots));
  CHECK_GE(cache.dim(), 2);
  CHECK_EQ(slots.dim(), 1);
  CHECK_EQ(values.dim(), 2);
  CHECK_EQ(values.size(0), slots.numel());
  CHECK_LE(slots.numel(), 384);
  const int64_t width = cache.size(-1);
  CHECK_GT(width, 0);
  CHECK_EQ(values.size(1), width);
  if (slots.numel() == 0) {
    return;
  }
  torch::DeviceGuard guard(cache.device());
  if (slots.scalar_type() == torch::kInt32) {
    launch_dsv41_scatter_small_cache<int32_t>(cache, slots, values);
  } else {
    launch_dsv41_scatter_small_cache<int64_t>(cache, slots, values);
  }
  check_musa_kernel_launch("dsv41 native small-row latest-wins cache scatter");
}

void deepseek_v41_scatter_prefill_cache_native(const torch::Tensor& cache,
                                               const torch::Tensor& slots,
                                               const torch::Tensor& values) {
  CHECK(cache.defined() && slots.defined() && values.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(cache.device(), values.device());
  CHECK_EQ(cache.device(), slots.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(values.scalar_type(), cache.scalar_type());
  CHECK(slots.scalar_type() == torch::kInt32 ||
        slots.scalar_type() == torch::kInt64);
  CHECK(cache.is_contiguous() && slots.is_contiguous() &&
        values.is_contiguous());
  CHECK(!cache.is_alias_of(values) && !cache.is_alias_of(slots));
  CHECK_GE(cache.dim(), 2);
  CHECK_EQ(slots.dim(), 1);
  CHECK_EQ(values.dim(), 2);
  CHECK_EQ(values.size(0), slots.numel());
  CHECK_LE(slots.numel(), 512);
  const int64_t width = cache.size(-1);
  CHECK_GT(width, 0);
  CHECK_EQ(values.size(1), width);
  if (slots.numel() == 0) {
    return;
  }
  torch::DeviceGuard guard(cache.device());
  if (slots.scalar_type() == torch::kInt32) {
    launch_dsv41_scatter_prefill_cache<int32_t>(cache, slots, values);
  } else {
    launch_dsv41_scatter_prefill_cache<int64_t>(cache, slots, values);
  }
  check_musa_kernel_launch(
      "dsv41 native prefill-row latest-wins cache scatter");
}

void deepseek_v41_scatter_wide_prefill_cache_native(
    const torch::Tensor& cache,
    const torch::Tensor& table,
    int64_t start_position,
    const torch::Tensor& values) {
  CHECK(cache.defined() && table.defined() && values.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(cache.device(), values.device());
  CHECK_EQ(cache.device(), table.device());
  CHECK_EQ(cache.scalar_type(), torch::kBFloat16);
  CHECK_EQ(values.scalar_type(), cache.scalar_type());
  CHECK(table.scalar_type() == torch::kInt32 ||
        table.scalar_type() == torch::kInt64);
  CHECK(cache.is_contiguous() && table.is_contiguous() &&
        values.is_contiguous());
  CHECK(!cache.is_alias_of(values) && !cache.is_alias_of(table));
  CHECK_EQ(cache.dim(), 3);
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(table.size(0), 1);
  CHECK_GT(table.size(1), 0);
  CHECK_EQ(values.dim(), 2);
  CHECK_EQ(values.size(1), cache.size(2));
  // Wave 5D-6 (Claude R28): relax floor to >6 for non-partitioned prefill tail!
  CHECK_GE(values.size(0), 1);
  CHECK_LE(values.size(0), 65536);
  CHECK_GE(start_position, 0);
  torch::DeviceGuard guard(cache.device());
  if (table.scalar_type() == torch::kInt32) {
    launch_dsv41_scatter_wide_prefill_cache<int32_t>(
        cache, table, start_position, values);
  } else {
    launch_dsv41_scatter_wide_prefill_cache<int64_t>(
        cache, table, start_position, values);
  }
}

void deepseek_v4_scatter_cache(torch::Tensor cache,
                               torch::Tensor slot_ids,
                               torch::Tensor values) {
  if (!cache.defined() || !slot_ids.defined() || !values.defined() ||
      cache.numel() == 0 || slot_ids.numel() == 0 || values.numel() == 0) {
    return;
  }
  CHECK_EQ(cache.scalar_type(), values.scalar_type())
      << "DeepSeek-V4 scatter cache expects cache/value dtype match.";
  CHECK_EQ(cache.device(), values.device())
      << "DeepSeek-V4 scatter cache expects cache/value device match.";
  CHECK(cache.is_contiguous())
      << "DeepSeek-V4 scatter cache expects contiguous cache.";
  CHECK_GE(values.dim(), 1)
      << "DeepSeek-V4 scatter cache expects value dim >= 1.";
  CHECK(slot_ids.scalar_type() == torch::kInt32 ||
        slot_ids.scalar_type() == torch::kInt64)
      << "DeepSeek-V4 scatter cache expects int32/int64 slot mapping.";

  auto value_2d =
      values.reshape({-1, values.size(values.dim() - 1)}).contiguous();
  const int64_t value_width = value_2d.size(1);
  const int64_t cache_width = cache.size(cache.dim() - 1);
  CHECK_GT(value_width, 0);
  CHECK_GT(cache_width, 0);
  CHECK_EQ(cache.numel() % cache_width, 0)
      << "DeepSeek-V4 scatter cache cannot flatten destination cache.";
  auto cache_2d = cache.view({-1, cache_width});
  const int64_t cache_rows = cache_2d.size(0);
  auto slots = slot_ids.reshape({-1});
  if (slots.device() != cache.device()) {
    slots = slots.to(cache.device());
  }
  slots = slots.contiguous();

  const int64_t update_rows =
      std::min<int64_t>(slots.size(0), value_2d.size(0));
  if (update_rows <= 0) {
    return;
  }
  constexpr int64_t kFlashMlaRopeHeadDim = 64;
  if (cache_width != value_width) {
    CHECK_EQ(cache_width, value_width + kFlashMlaRopeHeadDim)
        << "DeepSeek-V4 scatter only supports equal row widths or the "
           "FlashMLA [V, Kpe] cache layout.";
    if (slots.scalar_type() == torch::kInt32) {
      dispatch_dsv4_scatter_flashmla_cache<int32_t>(value_2d,
                                                    cache_2d,
                                                    slots,
                                                    update_rows,
                                                    cache_rows,
                                                    value_width,
                                                    cache_width,
                                                    kFlashMlaRopeHeadDim);
    } else {
      dispatch_dsv4_scatter_flashmla_cache<int64_t>(value_2d,
                                                    cache_2d,
                                                    slots,
                                                    update_rows,
                                                    cache_rows,
                                                    value_width,
                                                    cache_width,
                                                    kFlashMlaRopeHeadDim);
    }
    return;
  }

  const int64_t row_bytes = value_width * value_2d.element_size();
  if (slots.scalar_type() == torch::kInt32) {
    dispatch_dsv4_scatter_cache<int32_t>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  } else {
    dispatch_dsv4_scatter_cache<int64_t>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  }
}

void deepseek_v4_pack_fp8_cache(torch::Tensor cache,
                                torch::Tensor slot_ids,
                                torch::Tensor values) {
#if defined(USE_DCU)
  CHECK(false) << "DeepSeek-V4 MODEL1 FP8 cache packing is not implemented "
                  "for DCU.";
#else
  if (!cache.defined() || !slot_ids.defined() || !values.defined() ||
      cache.numel() == 0 || slot_ids.numel() == 0 || values.numel() == 0) {
    return;
  }
  CHECK_EQ(cache.scalar_type(), torch::kUInt8)
      << "DeepSeek-V4 MODEL1 cache must be uint8.";
  CHECK_EQ(values.scalar_type(), torch::kBFloat16)
      << "DeepSeek-V4 MODEL1 pack expects BF16 latent rows.";
  CHECK_EQ(cache.device(), values.device());
  CHECK_EQ(slot_ids.device(), values.device());
  CHECK_EQ(cache.dim(), 4)
      << "DeepSeek-V4 MODEL1 cache must be [blocks, block, 1, 584].";
  CHECK_EQ(cache.size(2), 1);
  CHECK_EQ(cache.size(3), kModel1BytesPerToken);
  CHECK_EQ(cache.stride(3), 1)
      << "DeepSeek-V4 MODEL1 cache bytes must be contiguous.";
  CHECK_GE(cache.stride(0), cache.size(1) * kModel1BytesPerToken)
      << "DeepSeek-V4 MODEL1 page stride is too small.";
  CHECK(slot_ids.scalar_type() == torch::kInt32 ||
        slot_ids.scalar_type() == torch::kInt64)
      << "DeepSeek-V4 MODEL1 slot mapping must be int32/int64.";

  auto value_2d = values.reshape({-1, values.size(-1)}).contiguous();
  CHECK_EQ(value_2d.size(1), kModel1HeadDim)
      << "DeepSeek-V4 MODEL1 pack expects 512-dimensional latent rows.";
  auto slots = slot_ids.reshape({-1}).contiguous();
  const int64_t update_rows =
      std::min<int64_t>(slots.size(0), value_2d.size(0));
  if (update_rows <= 0) {
    return;
  }
  const int64_t num_blocks = cache.size(0);
  const int64_t block_size = cache.size(1);
  const int64_t page_stride_bytes = cache.stride(0);
  if (slots.scalar_type() == torch::kInt32) {
    dispatch_dsv4_pack_model1_fp8_cache<int32_t>(value_2d,
                                                 cache,
                                                 slots,
                                                 update_rows,
                                                 num_blocks,
                                                 block_size,
                                                 page_stride_bytes);
  } else {
    dispatch_dsv4_pack_model1_fp8_cache<int64_t>(value_2d,
                                                 cache,
                                                 slots,
                                                 update_rows,
                                                 num_blocks,
                                                 block_size,
                                                 page_stride_bytes);
  }
  // The pack kernel is capture-safe, but its legacy cross-stream completion
  // event is not: recording it while the MUSA Graph owns the capture stream
  // creates a dependency on the uncaptured producer stream. Graph replay is
  // already ordered by the captured kernel sequence, so keep this handoff only
  // for eager execution.
  if (is_stream_capturing()) {
    dsv4_model1_pack_event_recorded = false;
    return;
  }
  if (dsv4_model1_pack_event == nullptr) {
    check_musa_runtime(
        musaEventCreateWithFlags(&dsv4_model1_pack_event, musaEventDisableTiming));
  }
  check_musa_runtime(musaEventRecord(dsv4_model1_pack_event,
                                     current_dsv4_cache_stream()));
  dsv4_model1_pack_event_recorded = true;
#endif
}

void deepseek_v4_wait_model1_pack_event() {
  if (!dsv4_model1_pack_event_recorded || is_stream_capturing()) {
    // A stale eager event cannot be waited on from a Graph capture stream:
    // MUSA rejects that as a dependency on uncaptured work. During capture
    // pack and its consumers are already ordered in the same graph stream.
    return;
  }
  check_musa_runtime(musaStreamWaitEvent(
      c10::musa::getCurrentMUSAStream().stream(), dsv4_model1_pack_event, 0));
}

void deepseek_v4_indexer_cache_quant_scatter(torch::Tensor cache,
                                             torch::Tensor scale_cache,
                                             torch::Tensor slot_ids,
                                             torch::Tensor values) {
  if (!cache.defined() || !scale_cache.defined() || !slot_ids.defined() ||
      !values.defined() || cache.numel() == 0 || scale_cache.numel() == 0 ||
      slot_ids.numel() == 0 || values.numel() == 0) {
    return;
  }
  CHECK_EQ(cache.scalar_type(), torch::kInt8);
  CHECK_EQ(scale_cache.scalar_type(), torch::kFloat16);
  CHECK_EQ(cache.device(), values.device());
  CHECK_EQ(scale_cache.device(), values.device());
  CHECK(cache.is_contiguous());
  CHECK(scale_cache.is_contiguous());
  CHECK(slot_ids.scalar_type() == torch::kInt32 ||
        slot_ids.scalar_type() == torch::kInt64);

  auto values_2d = values.reshape({-1, values.size(-1)}).contiguous();
  const int64_t row_width = values_2d.size(1);
  CHECK_EQ(cache.size(-1), row_width);
  auto cache_2d = cache.view({-1, row_width});
  auto scales_1d = scale_cache.reshape({-1});
  CHECK_EQ(scales_1d.size(0), cache_2d.size(0));
  auto slots = slot_ids.reshape({-1});
  if (slots.device() != cache.device()) {
    slots = slots.to(cache.device());
  }
  slots = slots.contiguous();
  const int64_t update_rows =
      std::min<int64_t>(values_2d.size(0), slots.size(0));
  if (update_rows <= 0) {
    return;
  }
  if (slots.scalar_type() == torch::kInt32) {
    dispatch_dsv4_indexer_cache_quant_scatter<int32_t>(values_2d,
                                                       cache_2d,
                                                       scales_1d,
                                                       slots,
                                                       update_rows,
                                                       cache_2d.size(0),
                                                       row_width);
  } else {
    dispatch_dsv4_indexer_cache_quant_scatter<int64_t>(values_2d,
                                                       cache_2d,
                                                       scales_1d,
                                                       slots,
                                                       update_rows,
                                                       cache_2d.size(0),
                                                       row_width);
  }
}

torch::Tensor deepseek_v4_indexer_cache_gather(
    const torch::Tensor& cache,
    const torch::Tensor& scale_cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    torch::ScalarType output_dtype,
    const std::optional<torch::Tensor>& output) {
  CHECK(cache.defined() && scale_cache.defined() && block_table.defined());
  CHECK_EQ(cache.scalar_type(), torch::kInt8);
  CHECK_EQ(scale_cache.scalar_type(), torch::kFloat16);
  CHECK_GE(cache.dim(), 3);
  CHECK_EQ(block_table.dim(), 2);
  CHECK_GE(sequence_index, 0);
  CHECK_LT(sequence_index, block_table.size(0));
  CHECK_GT(kv_len, 0);
  CHECK(cache.is_contiguous());
  CHECK(scale_cache.is_contiguous());
  CHECK(block_table.is_contiguous());
  CHECK(block_table.scalar_type() == torch::kInt32 ||
        block_table.scalar_type() == torch::kInt64);

  const int64_t num_blocks = cache.size(0);
  const int64_t block_size = cache.size(1);
  const int64_t row_width = cache.size(-1);
  const int64_t gather_len =
      std::min<int64_t>(kv_len, block_table.size(1) * block_size);
  CHECK_GT(gather_len, 0);
  CHECK_EQ(scale_cache.numel(), num_blocks * block_size);
  torch::Tensor out = output.has_value()
                          ? output.value()
                          : torch::empty({gather_len, row_width},
                                         cache.options().dtype(output_dtype));
  CHECK_EQ(out.sizes(), torch::IntArrayRef({gather_len, row_width}));
  CHECK_EQ(out.scalar_type(), output_dtype);
  CHECK(out.is_contiguous());
  DISPATCH_FLOATING_TYPES(output_dtype, "dsv4_indexer_cache_gather", [&] {
    dispatch_dsv4_indexer_cache_gather<scalar_t>(cache,
                                                 scale_cache,
                                                 block_table,
                                                 out,
                                                 sequence_index,
                                                 gather_len,
                                                 row_width,
                                                 block_size,
                                                 num_blocks,
                                                 block_table.size(1));
  });
  return out;
}

static torch::Tensor deepseek_v4_indexer_topk_impl(
    const torch::Tensor& query,
    const torch::Tensor& weights,
    const torch::Tensor& cache,
    const torch::Tensor& scale_cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    int64_t topk,
    int64_t query_absolute_start,
    int64_t compress_ratio,
    const std::optional<torch::Tensor>& output,
    const torch::Tensor& mate_compressed_block_table,
    const torch::Tensor& mate_swa_block_table,
    int64_t mate_kv_len,
    int64_t mate_window_size,
    int64_t mate_block_size,
    const std::optional<torch::Tensor>& mate_physical_indices,
    const std::optional<torch::Tensor>& mate_extra_physical_indices,
    const torch::Tensor& dynamic_kv_len,
    int64_t query_rows_per_sequence = 0,
    int64_t sequence_count = 1) {
  CHECK(query.defined() && weights.defined() && cache.defined() &&
        scale_cache.defined() && block_table.defined());
  CHECK_EQ(query.dim(), 3);
  const int64_t query_rows = query.size(0);
  CHECK_GT(query_rows, 0);
  const int64_t effective_query_rows_per_sequence =
      query_rows_per_sequence > 0 ? query_rows_per_sequence : query_rows;
  const int64_t effective_sequence_count = std::max<int64_t>(sequence_count, 1);
  CHECK_EQ(query_rows,
           effective_query_rows_per_sequence * effective_sequence_count);
  CHECK(query_rows == 1 || dynamic_kv_len.defined())
      << "Batched indexer requires one device causal KV length per query.";
  CHECK_EQ(weights.sizes(), torch::IntArrayRef({query_rows, query.size(1)}));
  CHECK_EQ(weights.scalar_type(), torch::kFloat32);
  CHECK_EQ(cache.scalar_type(), torch::kInt8);
  CHECK_EQ(scale_cache.scalar_type(), torch::kFloat16);
  CHECK_EQ(cache.size(-1), query.size(2));
  CHECK_EQ(scale_cache.numel(), cache.size(0) * cache.size(1));
  CHECK_EQ(block_table.dim(), 2);
  CHECK(block_table.scalar_type() == torch::kInt32 ||
        block_table.scalar_type() == torch::kInt64);
  CHECK_GE(sequence_index, 0);
  CHECK_LE(sequence_index + effective_sequence_count, block_table.size(0));
  CHECK_GT(kv_len, 0);
  CHECK_GT(topk, 0);
  CHECK_GT(compress_ratio, 0);
  if (dynamic_kv_len.defined()) {
    CHECK_EQ(dynamic_kv_len.numel(), query_rows);
    CHECK_EQ(dynamic_kv_len.scalar_type(), torch::kInt32);
    CHECK_EQ(dynamic_kv_len.device(), query.device());
    CHECK(dynamic_kv_len.is_contiguous());
    CHECK_EQ(compress_ratio, 4);
    CHECK_EQ(topk, kIndexerRadixTopk);
    CHECK_GE(kv_len, kIndexerRadixTopk);
  }
  CHECK(query.is_contiguous() && weights.is_contiguous() &&
        cache.is_contiguous() && scale_cache.is_contiguous() &&
        block_table.is_contiguous());

  const bool mate_mapping_requested = mate_compressed_block_table.defined() ||
                                      mate_swa_block_table.defined() ||
                                      mate_physical_indices.has_value() ||
                                      mate_extra_physical_indices.has_value();
  torch::Tensor mate_main_output;
  torch::Tensor mate_extra_output;
  if (mate_mapping_requested) {
    CHECK(mate_compressed_block_table.defined() &&
          mate_swa_block_table.defined() && mate_physical_indices.has_value() &&
          mate_extra_physical_indices.has_value());
    CHECK(mate_compressed_block_table.scalar_type() == torch::kInt32 ||
          mate_compressed_block_table.scalar_type() == torch::kInt64);
    CHECK(mate_swa_block_table.scalar_type() == torch::kInt32 ||
          mate_swa_block_table.scalar_type() == torch::kInt64);
    CHECK(mate_compressed_block_table.is_contiguous());
    CHECK(mate_swa_block_table.is_contiguous());
    CHECK_EQ(mate_compressed_block_table.device(), query.device());
    CHECK_EQ(mate_swa_block_table.device(), query.device());
    CHECK_GE(mate_compressed_block_table.size(0),
             sequence_index + effective_sequence_count);
    CHECK_GE(mate_swa_block_table.size(0),
             sequence_index + effective_sequence_count);
    CHECK_GE(mate_kv_len, 0);
    CHECK_GE(mate_window_size, 0);
    CHECK_GT(mate_block_size, 0);
    mate_main_output = mate_physical_indices.value();
    mate_extra_output = mate_extra_physical_indices.value();
    CHECK_EQ(mate_main_output.scalar_type(), torch::kInt32);
    CHECK_EQ(mate_extra_output.scalar_type(), torch::kInt32);
    CHECK_EQ(mate_main_output.sizes(), torch::IntArrayRef({query_rows, topk}));
    CHECK_EQ(mate_extra_output.sizes(), torch::IntArrayRef({query_rows, 128}));
    CHECK(mate_main_output.is_contiguous());
    CHECK(mate_extra_output.is_contiguous());
  }

  const int64_t valid_count = dynamic_kv_len.defined()
      ? kv_len
      : std::clamp<int64_t>(
            (query_absolute_start + 1) / compress_ratio, 0, kv_len);
  const int64_t selected_count = std::min<int64_t>(topk, valid_count);
  torch::Tensor indices =
      output.has_value()
          ? output.value()
          : torch::empty({query_rows, topk}, cache.options().dtype(torch::kInt32));
  CHECK_EQ(indices.sizes(), torch::IntArrayRef({query_rows, topk}));
  CHECK_EQ(indices.scalar_type(), torch::kInt32);
  CHECK(indices.is_contiguous());
  check_musa_runtime(musaMemsetAsync(indices.data_ptr<int32_t>(),
                                     0xff,
                                     indices.numel() * sizeof(int32_t),
                                     current_dsv4_cache_stream()));
  const auto prepare_mate_mapping = [&](bool mapping_already_fused) {
    if (!mate_mapping_requested || mapping_already_fused) {
      return;
    }
    deepseek_v4_prepare_mate_dsa_indices(indices,
                                         mate_compressed_block_table,
                                         mate_swa_block_table,
                                         sequence_index,
                                         mate_kv_len,
                                         mate_window_size,
                                         mate_block_size,
                                         mate_main_output,
                                         mate_extra_output);
  };
  if (selected_count == 0) {
    prepare_mate_mapping(/*mapping_already_fused=*/false);
    return indices;
  }

  if (dsv4_musa_indexer_radix_topk_enabled()) {
    // SGLang skips scoring when every causal key is selected. The sparse
    // attention result depends on the selected set, not score order.
    if (selected_count == valid_count && !dynamic_kv_len.defined()) {
      dsv4_indexer_all_valid_kernel<<<1,
                                      kIndexerCacheBlockSize,
                                      0,
                                      current_dsv4_cache_stream()>>>(
          indices.data_ptr<int32_t>(), selected_count, topk);
      check_musa_kernel_launch("dsv4 kernel");
      prepare_mate_mapping(/*mapping_already_fused=*/false);
      return indices;
    }
    if (topk == kIndexerRadixTopk && selected_count == kIndexerRadixTopk &&
        (valid_count > kIndexerRadixTopk || dynamic_kv_len.defined())) {
      auto& workspace = dsv4_indexer_single_topk_workspace(
          query, selected_count, valid_count);
      auto scores = workspace.scores.narrow(0, 0, query_rows * valid_count)
                        .view({query_rows, valid_count});
      if (dsv4_musa_indexer_fused_score_radix_enabled()) {
        check_musa_runtime(musaMemsetAsync(workspace.lock.data_ptr<int32_t>(),
                                           0,
                                           query_rows * sizeof(int32_t),
                                           current_dsv4_cache_stream()));
        bool fused_launched = false;
        DISPATCH_FLOATING_TYPES(
            query.scalar_type(), "dsv4_indexer_paged_score_fused_radix", [&] {
              if (block_table.scalar_type() == torch::kInt32) {
                fused_launched =
                    dispatch_dsv4_indexer_paged_score_fused_radix_mate_types<
                        scalar_t,
                        int32_t>(query,
                                 weights,
                                 cache,
                                 scale_cache,
                                 block_table,
                                 scores,
                                 indices,
                                 workspace.lock,
                                 sequence_index,
                                 valid_count,
                                 dynamic_kv_len,
                                 mate_compressed_block_table,
                                 mate_swa_block_table,
                                 mate_main_output,
                                 mate_extra_output,
                                 mate_kv_len,
                                 mate_window_size,
                                 mate_block_size,
                                 sequence_index,
                                 effective_query_rows_per_sequence,
                                 effective_sequence_count);
              } else {
                fused_launched =
                    dispatch_dsv4_indexer_paged_score_fused_radix_mate_types<
                        scalar_t,
                        int64_t>(query,
                                 weights,
                                 cache,
                                 scale_cache,
                                 block_table,
                                 scores,
                                 indices,
                                 workspace.lock,
                                 sequence_index,
                                 valid_count,
                                 dynamic_kv_len,
                                 mate_compressed_block_table,
                                 mate_swa_block_table,
                                 mate_main_output,
                                 mate_extra_output,
                                 mate_kv_len,
                                 mate_window_size,
                                 mate_block_size,
                                 sequence_index,
                                 effective_query_rows_per_sequence,
                                 effective_sequence_count);
              }
            });
        if (fused_launched) {
          prepare_mate_mapping(
              /*mapping_already_fused=*/mate_mapping_requested);
          return indices;
        }
      }
      CHECK(!dynamic_kv_len.defined())
          << "Dynamic Graph indexer requires the fused device-length kernel";
      DISPATCH_FLOATING_TYPES(
          query.scalar_type(), "dsv4_indexer_paged_score_radix_topk", [&] {
            dispatch_dsv4_indexer_paged_score<scalar_t>(query,
                                                        weights,
                                                        cache,
                                                        scale_cache,
                                                        block_table,
                                                        scores,
                                                        sequence_index,
                                                        valid_count,
                                                        query_absolute_start,
                                                        compress_ratio);
          });
      dispatch_dsv4_indexer_radix_topk(scores, indices, valid_count);
      prepare_mate_mapping(/*mapping_already_fused=*/false);
      return indices;
    }
  }

  if (dsv4_musa_indexer_single_kernel_topk_enabled()) {
    auto& workspace = dsv4_indexer_single_topk_workspace(query, selected_count);
    check_musa_runtime(musaMemsetAsync(workspace.lock.data_ptr<int32_t>(),
                                       0,
                                       sizeof(int32_t),
                                       current_dsv4_cache_stream()));
    DISPATCH_FLOATING_TYPES(
        query.scalar_type(), "dsv4_indexer_paged_score_topk", [&] {
          dispatch_dsv4_indexer_paged_score_topk<scalar_t>(query,
                                                           weights,
                                                           cache,
                                                           scale_cache,
                                                           block_table,
                                                           workspace.values,
                                                           indices,
                                                           workspace.lock,
                                                           sequence_index,
                                                           valid_count,
                                                           selected_count);
        });
    prepare_mate_mapping(/*mapping_already_fused=*/false);
    return indices;
  }

  // Production MODEL1 uses the fused score/radix path above. Keep a generic
  // Torch fallback for unsupported top-k shapes instead of depending on a
  // CUDA-private AIR TopK header from the MUSA backend.
  auto& cached_workspace =
      dsv4_indexer_single_topk_workspace(query, selected_count, kv_len);
  auto scores = cached_workspace.scores.narrow(0, 0, kv_len).view({1, kv_len});
  DISPATCH_FLOATING_TYPES(query.scalar_type(), "dsv4_indexer_paged_score", [&] {
    dispatch_dsv4_indexer_paged_score<scalar_t>(query,
                                                weights,
                                                cache,
                                                scale_cache,
                                                block_table,
                                                scores,
                                                sequence_index,
                                                kv_len,
                                                query_absolute_start,
                                                compress_ratio);
  });

  auto topk_result = torch::topk(scores,
                                 selected_count,
                                 /*dim=*/-1,
                                 /*largest=*/true,
                                 /*sorted=*/true);
  indices.narrow(/*dim=*/1, /*start=*/0, selected_count)
      .copy_(std::get<1>(topk_result).to(torch::kInt32));
  prepare_mate_mapping(/*mapping_already_fused=*/false);
  return indices;
}

torch::Tensor deepseek_v41_indexer_filter_selected(
    const torch::Tensor& scores,
    const torch::Tensor& indices,
    const torch::Tensor& visible) {
  CHECK(scores.defined() && scores.device().is_privateuseone());
  CHECK(indices.defined() && visible.defined());
  CHECK_EQ(indices.device(), scores.device());
  CHECK_EQ(visible.device(), scores.device());
  CHECK_EQ(scores.scalar_type(), torch::kFloat32);
  CHECK_EQ(indices.scalar_type(), torch::kInt64);
  CHECK(visible.scalar_type() == torch::kInt64 ||
        visible.scalar_type() == torch::kInt32);
  CHECK_EQ(scores.dim(), 2);
  CHECK_EQ(indices.dim(), 2);
  CHECK_EQ(visible.dim(), 1);
  CHECK_EQ(scores.size(0), indices.size(0));
  CHECK_EQ(visible.size(0), indices.size(0));
  CHECK_GT(indices.size(0), 0);
  CHECK_LE(indices.size(0), 6);
  CHECK_EQ(indices.size(1), kVerifyIndexCount);
  CHECK_GE(scores.size(1), indices.size(1));
  CHECK_LE(scores.size(1), 65536);
  torch::DeviceGuard guard(scores.device());
  const torch::Tensor contiguous_scores = scores.contiguous();
  const torch::Tensor row_indices =
      indices.stride(1) == 1 ? indices : indices.contiguous();
  const torch::Tensor contiguous_visible = visible.contiguous();
  torch::Tensor result =
      torch::empty(indices.sizes(), indices.options().dtype(torch::kInt32));
  const auto rows = static_cast<uint32_t>(indices.size(0));
  const auto stream = current_dsv4_cache_stream();
  if (visible.scalar_type() == torch::kInt64) {
    dsv41_indexer_filter_selected_kernel<<<rows,
                                           kVerifyIndexThreads,
                                           0,
                                           stream>>>(
        contiguous_scores.data_ptr<float>(),
        row_indices.data_ptr<int64_t>(),
        contiguous_visible.data_ptr<int64_t>(),
        result.data_ptr<int32_t>(),
        scores.size(1),
        row_indices.stride(0));
  } else {
    dsv41_indexer_filter_selected_kernel<<<rows,
                                           kVerifyIndexThreads,
                                           0,
                                           stream>>>(
        contiguous_scores.data_ptr<float>(),
        row_indices.data_ptr<int64_t>(),
        contiguous_visible.data_ptr<int32_t>(),
        result.data_ptr<int32_t>(),
        scores.size(1),
        row_indices.stride(0));
  }
  check_musa_kernel_launch("V4.1 stable indexer verify filter");
  return result;
}

torch::Tensor deepseek_v4_indexer_topk(
    const torch::Tensor& query, const torch::Tensor& weights,
    const torch::Tensor& cache, const torch::Tensor& scale_cache,
    const torch::Tensor& block_table, int64_t sequence_index, int64_t kv_len,
    int64_t topk, int64_t query_absolute_start, int64_t compress_ratio,
    const std::optional<torch::Tensor>& output,
    const torch::Tensor& mate_compressed_block_table,
    const torch::Tensor& mate_swa_block_table, int64_t mate_kv_len,
    int64_t mate_window_size, int64_t mate_block_size,
    const std::optional<torch::Tensor>& mate_physical_indices,
    const std::optional<torch::Tensor>& mate_extra_physical_indices) {
  return deepseek_v4_indexer_topk_impl(
      query, weights, cache, scale_cache, block_table, sequence_index, kv_len,
      topk, query_absolute_start, compress_ratio, output,
      mate_compressed_block_table, mate_swa_block_table, mate_kv_len,
      mate_window_size, mate_block_size, mate_physical_indices,
      mate_extra_physical_indices, torch::Tensor());
}

torch::Tensor deepseek_v4_indexer_topk_graph(
    const torch::Tensor& query, const torch::Tensor& weights,
    const torch::Tensor& cache, const torch::Tensor& scale_cache,
    const torch::Tensor& block_table, int64_t sequence_index, int64_t kv_capacity,
    int64_t topk, const torch::Tensor& output,
    const torch::Tensor& mate_compressed_block_table,
    const torch::Tensor& mate_swa_block_table, int64_t mate_window_size,
    int64_t mate_block_size, const torch::Tensor& mate_physical_indices,
    const torch::Tensor& mate_extra_physical_indices,
    const torch::Tensor& dynamic_kv_len) {
  CHECK(dynamic_kv_len.defined());
  CHECK(output.defined() && mate_physical_indices.defined() &&
        mate_extra_physical_indices.defined());
  return deepseek_v4_indexer_topk_impl(
      query, weights, cache, scale_cache, block_table, sequence_index, kv_capacity,
      topk, /*query_absolute_start=*/0, /*compress_ratio=*/4, output,
      mate_compressed_block_table, mate_swa_block_table, /*mate_kv_len=*/0,
      mate_window_size, mate_block_size, mate_physical_indices,
      mate_extra_physical_indices, dynamic_kv_len);
}

torch::Tensor deepseek_v4_indexer_topk_graph_batched(
    const torch::Tensor& query,
    const torch::Tensor& weights,
    const torch::Tensor& cache,
    const torch::Tensor& scale_cache,
    const torch::Tensor& block_table,
    int64_t query_rows_per_sequence,
    int64_t kv_capacity,
    int64_t topk,
    const torch::Tensor& output,
    const torch::Tensor& mate_compressed_block_table,
    const torch::Tensor& mate_swa_block_table,
    int64_t mate_window_size,
    int64_t mate_block_size,
    const torch::Tensor& mate_physical_indices,
    const torch::Tensor& mate_extra_physical_indices,
    const torch::Tensor& dynamic_kv_len) {
  CHECK(query_rows_per_sequence > 0);
  CHECK_EQ(query.size(0) % query_rows_per_sequence, 0);
  const int64_t sequence_count = query.size(0) / query_rows_per_sequence;
  return deepseek_v4_indexer_topk_impl(
      query, weights, cache, scale_cache, block_table,
      /*sequence_index=*/0, kv_capacity, topk, /*query_absolute_start=*/0,
      /*compress_ratio=*/4, output, mate_compressed_block_table,
      mate_swa_block_table, /*mate_kv_len=*/0, mate_window_size,
      mate_block_size, std::optional<torch::Tensor>(mate_physical_indices),
      std::optional<torch::Tensor>(mate_extra_physical_indices),
      dynamic_kv_len, query_rows_per_sequence, sequence_count);
}

void deepseek_v4_mate_causal_lengths(const torch::Tensor& kv_seq_lens,
                                     int64_t compress_ratio,
                                     int64_t topk,
                                     int64_t window,
                                     torch::Tensor topk_lengths,
                                     torch::Tensor extra_lengths) {
  CHECK_EQ(kv_seq_lens.dim(), 1);
  CHECK_GT(compress_ratio, 0);
  CHECK_GE(topk, 0);
  CHECK_GE(window, 0);
  for (const auto& tensor : {kv_seq_lens, topk_lengths, extra_lengths}) {
    CHECK(tensor.is_contiguous());
    CHECK_EQ(tensor.scalar_type(), torch::kInt32);
    CHECK_EQ(tensor.device(), kv_seq_lens.device());
    CHECK_EQ(tensor.sizes(), kv_seq_lens.sizes());
  }
  CHECK_GT(kv_seq_lens.numel(), 0);
  dsv4_mate_causal_lengths_kernel
      <<<(kv_seq_lens.numel() + 127) / 128, 128, 0, current_dsv4_cache_stream()>>>(
          kv_seq_lens.data_ptr<int32_t>(), topk_lengths.data_ptr<int32_t>(),
          extra_lengths.data_ptr<int32_t>(), kv_seq_lens.numel(), compress_ratio, topk, window);
  check_musa_kernel_launch("dsv4 MODEL1 causal lengths");
}

void deepseek_v4_prepare_c128_mate_indices(
    const torch::Tensor& kv_seq_lens,
    const torch::Tensor& compressed_block_table,
    const torch::Tensor& swa_block_table,
    int64_t block_size,
    torch::Tensor logical_indices,
    torch::Tensor physical_indices,
    torch::Tensor extra_physical_indices) {
  CHECK_EQ(kv_seq_lens.dim(), 1);
  CHECK_EQ(kv_seq_lens.scalar_type(), torch::kInt32);
  CHECK_GT(block_size, 0);
  CHECK_EQ(compressed_block_table.dim(), 2);
  CHECK_EQ(swa_block_table.dim(), 2);
  CHECK_EQ(compressed_block_table.size(0), 1);
  CHECK_EQ(swa_block_table.size(0), 1);
  CHECK_EQ(compressed_block_table.scalar_type(), swa_block_table.scalar_type());
  CHECK(compressed_block_table.scalar_type() == torch::kInt32 ||
        compressed_block_table.scalar_type() == torch::kInt64);
  CHECK_EQ(logical_indices.sizes(), torch::IntArrayRef({kv_seq_lens.size(0), 512}));
  CHECK_EQ(physical_indices.sizes(), logical_indices.sizes());
  CHECK_EQ(extra_physical_indices.sizes(), torch::IntArrayRef({kv_seq_lens.size(0), 128}));
  for (const auto& tensor : {logical_indices, physical_indices, extra_physical_indices}) {
    CHECK_EQ(tensor.scalar_type(), torch::kInt32);
  }
  for (const auto& tensor : {kv_seq_lens, compressed_block_table, swa_block_table,
                             logical_indices, physical_indices, extra_physical_indices}) {
    CHECK(tensor.is_contiguous());
    CHECK_EQ(tensor.device(), kv_seq_lens.device());
  }
  auto launch = [&](auto tag) {
    using Index = decltype(tag);
    dsv4_c128_mate_indices_kernel<Index>
        <<<kv_seq_lens.size(0), 256, 0, current_dsv4_cache_stream()>>>(
            kv_seq_lens.data_ptr<int32_t>(), compressed_block_table.data_ptr<Index>(),
            swa_block_table.data_ptr<Index>(), logical_indices.data_ptr<int32_t>(),
            physical_indices.data_ptr<int32_t>(), extra_physical_indices.data_ptr<int32_t>(),
            block_size, compressed_block_table.size(1), swa_block_table.size(1),
            512, kv_seq_lens.size(0));
  };
  if (compressed_block_table.scalar_type() == torch::kInt32) {
    launch(int32_t{0});
  } else {
    launch(int64_t{0});
  }
  check_musa_kernel_launch("dsv4 C128 causal MODEL1 indices");
}

void deepseek_v4_prepare_c128_mate_indices_batched(
    const torch::Tensor& kv_seq_lens,
    const torch::Tensor& compressed_block_table,
    const torch::Tensor& swa_block_table,
    int64_t block_size,
    int64_t query_width,
    torch::Tensor logical_indices,
    torch::Tensor physical_indices,
    torch::Tensor extra_physical_indices) {
  CHECK_EQ(query_width, 7);
  CHECK_EQ(kv_seq_lens.dim(), 1);
  CHECK_EQ(kv_seq_lens.scalar_type(), torch::kInt32);
  CHECK_GT(block_size, 0);
  CHECK_EQ(compressed_block_table.dim(), 2);
  CHECK_EQ(swa_block_table.dim(), 2);
  const int64_t sequences = compressed_block_table.size(0);
  CHECK_GT(sequences, 1);
  CHECK_LE(sequences, 16);
  CHECK_EQ(swa_block_table.size(0), sequences);
  CHECK_EQ(kv_seq_lens.numel(), sequences * query_width);
  CHECK_GT(compressed_block_table.size(1), 0);
  CHECK_GT(swa_block_table.size(1), 0);
  CHECK_EQ(compressed_block_table.scalar_type(), swa_block_table.scalar_type());
  CHECK(compressed_block_table.scalar_type() == torch::kInt32 ||
        compressed_block_table.scalar_type() == torch::kInt64);
  CHECK_EQ(logical_indices.sizes(), torch::IntArrayRef({kv_seq_lens.size(0), 512}));
  CHECK_EQ(physical_indices.sizes(), logical_indices.sizes());
  CHECK_EQ(extra_physical_indices.sizes(), torch::IntArrayRef({kv_seq_lens.size(0), 128}));
  for (const auto& tensor : {logical_indices, physical_indices, extra_physical_indices}) {
    CHECK_EQ(tensor.scalar_type(), torch::kInt32);
  }
  CHECK(!kv_seq_lens.device().is_cpu());
  for (const auto& tensor : {kv_seq_lens, compressed_block_table, swa_block_table,
                             logical_indices, physical_indices, extra_physical_indices}) {
    CHECK(tensor.is_contiguous());
    CHECK_EQ(tensor.device(), kv_seq_lens.device());
  }
  auto launch = [&](auto tag) {
    using Index = decltype(tag);
    dsv4_c128_mate_indices_kernel<Index, true>
        <<<kv_seq_lens.size(0), 256, 0, current_dsv4_cache_stream()>>>(
            kv_seq_lens.data_ptr<int32_t>(), compressed_block_table.data_ptr<Index>(),
            swa_block_table.data_ptr<Index>(), logical_indices.data_ptr<int32_t>(),
            physical_indices.data_ptr<int32_t>(), extra_physical_indices.data_ptr<int32_t>(),
            block_size, compressed_block_table.size(1), swa_block_table.size(1),
            512, query_width);
  };
  if (compressed_block_table.scalar_type() == torch::kInt32) {
    launch(int32_t{0});
  } else {
    launch(int64_t{0});
  }
  check_musa_kernel_launch("dsv4 batched C128 causal MODEL1 indices");
}

torch::Tensor deepseek_v4_logical_to_physical_topk(
    const torch::Tensor& logical_indices,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t block_size,
    const std::optional<torch::Tensor>& output) {
  CHECK(logical_indices.defined() && block_table.defined());
  CHECK_EQ(logical_indices.scalar_type(), torch::kInt32)
      << "DeepSeek-V4 logical TopK indices must be int32.";
  CHECK(block_table.scalar_type() == torch::kInt32 ||
        block_table.scalar_type() == torch::kInt64)
      << "DeepSeek-V4 block table must be int32/int64.";
  CHECK_EQ(block_table.dim(), 2);
  CHECK_GT(block_size, 0);
  CHECK_GT(logical_indices.size(-1), 0);
  CHECK_EQ(logical_indices.numel() % logical_indices.size(-1), 0);
  CHECK_GE(sequence_index, 0);
  CHECK_LT(sequence_index, block_table.size(0));
  CHECK_EQ(logical_indices.device(), block_table.device());
  CHECK(logical_indices.is_contiguous());
  CHECK(block_table.is_contiguous());

  torch::Tensor physical =
      output.has_value() ? output.value() : torch::empty_like(logical_indices);
  CHECK_EQ(physical.scalar_type(), torch::kInt32);
  CHECK_EQ(physical.device(), logical_indices.device());
  CHECK_EQ(physical.sizes(), logical_indices.sizes());
  CHECK(physical.is_contiguous());
  if (logical_indices.numel() == 0) {
    return physical;
  }

  const int64_t num_indices = logical_indices.numel();
  const int64_t grid_size =
      std::min<int64_t>((num_indices + kLogicalToPhysicalBlockSize - 1) /
                            kLogicalToPhysicalBlockSize,
                        65535);
  const dim3 grid(grid_size);
  const dim3 block(kLogicalToPhysicalBlockSize);
  const musaStream_t stream = current_dsv4_cache_stream();
  if (block_table.scalar_type() == torch::kInt32) {
    dsv4_logical_to_physical_topk_kernel<int32_t>
        <<<grid, block, 0, stream>>>(logical_indices.data_ptr<int32_t>(),
                                     block_table.data_ptr<int32_t>(),
                                     physical.data_ptr<int32_t>(),
                                     num_indices,
                                     sequence_index,
                                     block_table.size(1),
                                     block_size);
  } else {
    dsv4_logical_to_physical_topk_kernel<int64_t>
        <<<grid, block, 0, stream>>>(logical_indices.data_ptr<int32_t>(),
                                     block_table.data_ptr<int64_t>(),
                                     physical.data_ptr<int32_t>(),
                                     num_indices,
                                     sequence_index,
                                     block_table.size(1),
                                     block_size);
  }
  check_musa_kernel_launch("dsv4 kernel");
  return physical;
}

std::tuple<torch::Tensor, torch::Tensor> deepseek_v4_prepare_mate_dsa_indices(
    const torch::Tensor& logical_indices,
    const torch::Tensor& compressed_block_table,
    const torch::Tensor& swa_block_table,
    int64_t sequence_index,
    int64_t kv_len,
    int64_t window_size,
    int64_t block_size,
    const std::optional<torch::Tensor>& physical_indices,
    const std::optional<torch::Tensor>& extra_physical_indices) {
  constexpr int64_t kExtraTopk = 128;
  CHECK(logical_indices.defined() && compressed_block_table.defined() &&
        swa_block_table.defined());
  CHECK_EQ(logical_indices.scalar_type(), torch::kInt32);
  CHECK(compressed_block_table.scalar_type() == torch::kInt32 ||
        compressed_block_table.scalar_type() == torch::kInt64);
  CHECK(swa_block_table.scalar_type() == torch::kInt32 ||
        swa_block_table.scalar_type() == torch::kInt64);
  CHECK_GT(logical_indices.dim(), 0);
  CHECK_EQ(compressed_block_table.dim(), 2);
  CHECK_EQ(swa_block_table.dim(), 2);
  CHECK_EQ(logical_indices.device(), compressed_block_table.device());
  CHECK_EQ(logical_indices.device(), swa_block_table.device());
  CHECK(logical_indices.is_contiguous());
  CHECK(compressed_block_table.is_contiguous());
  CHECK(swa_block_table.is_contiguous());
  CHECK_GE(sequence_index, 0);
  CHECK_LT(sequence_index, compressed_block_table.size(0));
  CHECK_LT(sequence_index, swa_block_table.size(0));
  CHECK_GE(kv_len, 0);
  CHECK_GE(window_size, 0);
  CHECK_GT(block_size, 0);

  auto main_output = physical_indices.has_value()
                         ? physical_indices.value()
                         : torch::empty_like(logical_indices);
  auto extra_sizes = logical_indices.sizes().vec();
  extra_sizes.back() = kExtraTopk;
  auto extra_output =
      extra_physical_indices.has_value()
          ? extra_physical_indices.value()
          : torch::empty(extra_sizes, logical_indices.options());
  CHECK_EQ(main_output.sizes(), logical_indices.sizes());
  CHECK_EQ(extra_output.sizes(), torch::IntArrayRef(extra_sizes));
  CHECK_EQ(main_output.scalar_type(), torch::kInt32);
  CHECK_EQ(extra_output.scalar_type(), torch::kInt32);
  CHECK_EQ(main_output.device(), logical_indices.device());
  CHECK_EQ(extra_output.device(), logical_indices.device());
  CHECK(main_output.is_contiguous());
  CHECK(extra_output.is_contiguous());

  const int64_t total_indices = main_output.numel() + extra_output.numel();
  const dim3 block(kLogicalToPhysicalBlockSize);
  const dim3 grid(
      std::min<int64_t>((total_indices + kLogicalToPhysicalBlockSize - 1) /
                            kLogicalToPhysicalBlockSize,
                        65535));
  const int64_t num_query_rows =
      logical_indices.numel() / logical_indices.size(-1);
  const musaStream_t stream = current_dsv4_cache_stream();
#define LAUNCH_DSV4_PREPARE_MATE_DSA(COMPRESSED_T, SWA_T)   \
  dsv4_prepare_mate_dsa_indices_kernel<COMPRESSED_T, SWA_T> \
      <<<grid, block, 0, stream>>>(                         \
          logical_indices.data_ptr<int32_t>(),              \
          compressed_block_table.data_ptr<COMPRESSED_T>(),  \
          swa_block_table.data_ptr<SWA_T>(),                \
          main_output.data_ptr<int32_t>(),                  \
          extra_output.data_ptr<int32_t>(),                 \
          main_output.numel(),                              \
          extra_output.numel(),                             \
          num_query_rows,                                   \
          sequence_index,                                   \
          compressed_block_table.size(1),                   \
          swa_block_table.size(1),                          \
          kv_len,                                           \
          window_size,                                      \
          block_size)
  if (compressed_block_table.scalar_type() == torch::kInt32) {
    if (swa_block_table.scalar_type() == torch::kInt32) {
      LAUNCH_DSV4_PREPARE_MATE_DSA(int32_t, int32_t);
    } else {
      LAUNCH_DSV4_PREPARE_MATE_DSA(int32_t, int64_t);
    }
  } else if (swa_block_table.scalar_type() == torch::kInt32) {
    LAUNCH_DSV4_PREPARE_MATE_DSA(int64_t, int32_t);
  } else {
    LAUNCH_DSV4_PREPARE_MATE_DSA(int64_t, int64_t);
  }
#undef LAUNCH_DSV4_PREPARE_MATE_DSA
  check_musa_kernel_launch("dsv4 kernel");
  return {main_output, extra_output};
}

torch::Tensor deepseek_v4_compress_pool(
    const torch::Tensor& kv,
    const torch::Tensor& score,
    const torch::Tensor& ape,
    int64_t compress_ratio,
    int64_t head_dim,
    int64_t compressor_coeff,
    const std::optional<torch::Tensor>& output) {
  CHECK(kv.defined() && score.defined() && ape.defined());
  CHECK_EQ(kv.dim(), 2);
  CHECK_EQ(score.dim(), 2);
  CHECK_EQ(ape.dim(), 2);
  CHECK(kv.is_contiguous() && score.is_contiguous() && ape.is_contiguous());
  CHECK_EQ(kv.device(), score.device());
  CHECK_EQ(kv.device(), ape.device());
  CHECK_EQ(score.scalar_type(), torch::kFloat32);
  CHECK_EQ(ape.scalar_type(), torch::kFloat32);
  CHECK(compress_ratio == 4 || compress_ratio == 128);
  CHECK(compressor_coeff == 1 || compressor_coeff == 2);
  CHECK(compressor_coeff == 1 || compress_ratio == 4)
      << "Two-source compressor pooling is only defined for C4.";
  CHECK_GT(head_dim, 0);
  const int64_t width = compressor_coeff * head_dim;
  CHECK_EQ(kv.size(1), width);
  CHECK_EQ(score.sizes(), kv.sizes());
  CHECK_EQ(ape.size(0), compress_ratio);
  CHECK_EQ(ape.size(1), width);

  const int64_t compressed_rows = kv.size(0) / compress_ratio;
  auto result = output.has_value()
                    ? output.value()
                    : torch::empty({compressed_rows, head_dim}, kv.options());
  CHECK_EQ(result.scalar_type(), kv.scalar_type());
  CHECK_EQ(result.device(), kv.device());
  CHECK_EQ(result.dim(), 2);
  CHECK_EQ(result.size(0), compressed_rows);
  CHECK_EQ(result.size(1), head_dim);
  CHECK(result.is_contiguous());
  if (compressed_rows == 0) {
    return result;
  }

  const musaStream_t stream = current_dsv4_cache_stream();
  DISPATCH_FLOATING_TYPES(kv.scalar_type(), "dsv4_compress_pool", [&] {
    if (compress_ratio == 128 && compressor_coeff == 1) {
      const dim3 grid(compressed_rows,
                      (head_dim + kCompressPoolC128DimsPerBlock - 1) /
                          kCompressPoolC128DimsPerBlock);
      const dim3 block(kCompressPoolC128BlockSize);
      dsv4_compress_pool_c128_kernel<scalar_t>
          <<<grid, block, 0, stream>>>(kv.data_ptr<scalar_t>(),
                                       score.data_ptr<float>(),
                                       ape.data_ptr<float>(),
                                       result.data_ptr<scalar_t>(),
                                       head_dim);
    } else {
      const dim3 grid(compressed_rows);
      const dim3 block(kCompressPoolBlockSize);
      dsv4_compress_pool_kernel<scalar_t>
          <<<grid, block, 0, stream>>>(kv.data_ptr<scalar_t>(),
                                       score.data_ptr<float>(),
                                       ape.data_ptr<float>(),
                                       result.data_ptr<scalar_t>(),
                                       compress_ratio,
                                       head_dim,
                                       compressor_coeff);
    }
  });
  check_musa_kernel_launch("dsv4 kernel");
  return result;
}

torch::Tensor deepseek_v4_compress_decode(
    torch::Tensor kv_state,
    torch::Tensor score_state,
    const torch::Tensor& kv_step,
    const torch::Tensor& score_step,
    const torch::Tensor& ape,
    int64_t compress_ratio,
    int64_t head_dim,
    int64_t compressor_coeff,
    int64_t absolute_position,
    bool compute_boundary_output,
    const std::optional<torch::Tensor>& output) {
  CHECK(kv_state.defined() && score_state.defined() && kv_step.defined() &&
        score_step.defined() && ape.defined());
  CHECK(compress_ratio == 4 || compress_ratio == 128);
  CHECK((compress_ratio == 4 && compressor_coeff == 2) ||
        (compress_ratio == 128 && compressor_coeff == 1));
  CHECK_GT(head_dim, 0);
  CHECK_GE(absolute_position, 0);
  const int64_t state_rows = compress_ratio * compressor_coeff;
  const int64_t width = compressor_coeff * head_dim;
  CHECK_EQ(kv_state.sizes(), torch::IntArrayRef({state_rows, width}));
  CHECK_EQ(score_state.sizes(), kv_state.sizes());
  CHECK_EQ(kv_step.sizes(), torch::IntArrayRef({1, width}));
  CHECK_EQ(score_step.sizes(), kv_step.sizes());
  CHECK_EQ(ape.sizes(), torch::IntArrayRef({compress_ratio, width}));
  CHECK(kv_state.is_contiguous() && score_state.is_contiguous() &&
        kv_step.is_contiguous() && score_step.is_contiguous() &&
        ape.is_contiguous());
  CHECK_EQ(kv_state.scalar_type(), torch::kFloat32);
  CHECK_EQ(score_state.scalar_type(), torch::kFloat32);
  CHECK(kv_step.scalar_type() == torch::kFloat32 ||
        kv_step.scalar_type() == torch::kFloat16 ||
        kv_step.scalar_type() == torch::kBFloat16);
  CHECK_EQ(score_step.scalar_type(), kv_step.scalar_type());
  CHECK_EQ(ape.scalar_type(), torch::kFloat32);
  CHECK_EQ(kv_state.device(), score_state.device());
  CHECK_EQ(kv_state.device(), kv_step.device());
  CHECK_EQ(kv_state.device(), score_step.device());
  CHECK_EQ(kv_state.device(), ape.device());

  const bool at_boundary = (absolute_position + 1) % compress_ratio == 0;
  torch::Tensor result;
  void* output_ptr = nullptr;
  if (at_boundary && compute_boundary_output) {
    result = output.has_value()
                 ? output.value()
                 : torch::empty({1, head_dim}, kv_state.options());
    CHECK_EQ(result.sizes(), torch::IntArrayRef({1, head_dim}));
    CHECK_EQ(result.scalar_type(), kv_step.scalar_type());
    CHECK_EQ(result.device(), kv_state.device());
    CHECK(result.is_contiguous());
    output_ptr = result.data_ptr();
  }

  const int64_t ratio_position = absolute_position % compress_ratio;
  const dim3 block(compress_ratio == 4 ? kCompressDecodeC4BlockSize
                                       : kCompressDecodeC128BlockSize);
  const dim3 grid((head_dim + block.x - 1) / block.x);
  const musaStream_t stream = current_dsv4_cache_stream();
  DISPATCH_FLOATING_TYPES(kv_step.scalar_type(), "dsv4_compress_decode", [&] {
    if (compress_ratio == 4) {
      dsv4_compress_decode_c4_kernel<scalar_t>
          <<<grid, block, 0, stream>>>(kv_state.data_ptr<float>(),
                                       score_state.data_ptr<float>(),
                                       kv_step.data_ptr<scalar_t>(),
                                       score_step.data_ptr<scalar_t>(),
                                       ape.data_ptr<float>(),
                                       static_cast<scalar_t*>(output_ptr),
                                       head_dim,
                                       ratio_position,
                                       at_boundary,
                                       compute_boundary_output);
    } else {
      dsv4_compress_decode_c128_kernel<scalar_t>
          <<<grid, block, 0, stream>>>(kv_state.data_ptr<float>(),
                                       score_state.data_ptr<float>(),
                                       kv_step.data_ptr<scalar_t>(),
                                       score_step.data_ptr<scalar_t>(),
                                       ape.data_ptr<float>(),
                                       static_cast<scalar_t*>(output_ptr),
                                       head_dim,
                                       ratio_position,
                                       at_boundary,
                                       compute_boundary_output);
    }
  });
  check_musa_kernel_launch("dsv4 kernel");
  return result;
}

torch::Tensor deepseek_v4_compress_decode_sequence_c4(
    torch::Tensor kv_state,
    torch::Tensor score_state,
    const torch::Tensor& kv_steps,
    const torch::Tensor& score_steps,
    const torch::Tensor& ape,
    int64_t head_dim,
    int64_t absolute_start_position,
    const std::optional<torch::Tensor>& output) {
  CHECK(kv_state.defined() && score_state.defined() && kv_steps.defined() &&
        score_steps.defined() && ape.defined());
  CHECK_GT(head_dim, 0);
  CHECK_GE(absolute_start_position, 0);
  constexpr int64_t kCompressRatio = 4;
  constexpr int64_t kCompressorCoeff = 2;
  constexpr int64_t kStateRows = kCompressRatio * kCompressorCoeff;
  const int64_t width = kCompressorCoeff * head_dim;
  CHECK_EQ(kv_state.sizes(), torch::IntArrayRef({kStateRows, width}));
  CHECK_EQ(score_state.sizes(), kv_state.sizes());
  CHECK_EQ(kv_steps.dim(), 2);
  CHECK_EQ(score_steps.sizes(), kv_steps.sizes());
  CHECK_EQ(kv_steps.size(1), width);
  CHECK_EQ(ape.sizes(), torch::IntArrayRef({kCompressRatio, width}));
  CHECK(kv_state.is_contiguous() && score_state.is_contiguous() &&
        ape.is_contiguous());
  CHECK_EQ(kv_steps.stride(1), 1);
  CHECK_EQ(score_steps.stride(1), 1);
  CHECK_EQ(kv_state.scalar_type(), torch::kFloat32);
  CHECK_EQ(score_state.scalar_type(), torch::kFloat32);
  CHECK(kv_steps.scalar_type() == torch::kFloat32 ||
        kv_steps.scalar_type() == torch::kFloat16 ||
        kv_steps.scalar_type() == torch::kBFloat16);
  CHECK_EQ(score_steps.scalar_type(), kv_steps.scalar_type());
  CHECK_EQ(ape.scalar_type(), torch::kFloat32);
  CHECK_EQ(kv_state.device(), score_state.device());
  CHECK_EQ(kv_state.device(), kv_steps.device());
  CHECK_EQ(kv_state.device(), score_steps.device());
  CHECK_EQ(kv_state.device(), ape.device());

  const int64_t token_count = kv_steps.size(0);
  const int64_t first_boundary =
      (kCompressRatio - ((absolute_start_position + 1) % kCompressRatio)) %
      kCompressRatio;
  const int64_t boundary_count =
      first_boundary < token_count
          ? 1 + (token_count - 1 - first_boundary) / kCompressRatio
          : 0;
  auto result = output.has_value()
                    ? output.value()
                    : torch::empty({boundary_count, head_dim},
                                   kv_steps.options());
  CHECK_EQ(result.sizes(), torch::IntArrayRef({boundary_count, head_dim}));
  CHECK_EQ(result.scalar_type(), kv_steps.scalar_type());
  CHECK_EQ(result.device(), kv_steps.device());
  CHECK(result.is_contiguous());
  if (token_count == 0) {
    return result;
  }

  const dim3 block(kCompressDecodeSequenceC4BlockSize);
  const dim3 grid((head_dim + block.x - 1) / block.x);
  const musaStream_t stream = current_dsv4_cache_stream();
  DISPATCH_FLOATING_TYPES(
      kv_steps.scalar_type(), "dsv4_compress_decode_sequence_c4", [&] {
        dsv4_compress_decode_sequence_c4_kernel<scalar_t>
            <<<grid, block, 0, stream>>>(
                kv_state.data_ptr<float>(),
                score_state.data_ptr<float>(),
                kv_steps.data_ptr<scalar_t>(),
                kv_steps.stride(0),
                score_steps.data_ptr<scalar_t>(),
                score_steps.stride(0),
                ape.data_ptr<float>(),
                result.data_ptr<scalar_t>(),
                token_count,
                head_dim,
                absolute_start_position);
      });
  check_musa_kernel_launch("dsv4 compress decode sequence c4 kernel");
  return result;
}

torch::Tensor deepseek_v4_compress_decode_sequence_graph(
    torch::Tensor kv_state,
    torch::Tensor score_state,
    const torch::Tensor& kv_steps,
    const torch::Tensor& score_steps,
    const torch::Tensor& ape,
    int64_t compress_ratio,
    int64_t head_dim,
    const torch::Tensor& start_position,
    const torch::Tensor& output) {
  CHECK(compress_ratio == 4 || compress_ratio == 128);
  CHECK_GT(head_dim, 0);
  const int64_t coeff = compress_ratio == 4 ? 2 : 1;
  const int64_t width = coeff * head_dim;
  CHECK_EQ(kv_steps.dim(), 2);
  CHECK_EQ(kv_steps.size(1), width);
  CHECK_EQ(score_steps.sizes(), kv_steps.sizes());
  CHECK_EQ(kv_steps.stride(1), 1);
  CHECK_EQ(score_steps.stride(1), 1);
  CHECK_EQ(score_steps.scalar_type(), kv_steps.scalar_type());
  CHECK(kv_steps.scalar_type() == torch::kFloat32 ||
        kv_steps.scalar_type() == torch::kFloat16 ||
        kv_steps.scalar_type() == torch::kBFloat16);
  CHECK_EQ(kv_state.sizes(), torch::IntArrayRef({compress_ratio * coeff, width}));
  CHECK_EQ(score_state.sizes(), kv_state.sizes());
  CHECK_EQ(ape.sizes(), torch::IntArrayRef({compress_ratio, width}));
  CHECK_EQ(kv_state.scalar_type(), torch::kFloat32);
  CHECK_EQ(score_state.scalar_type(), torch::kFloat32);
  CHECK_EQ(ape.scalar_type(), torch::kFloat32);
  CHECK_EQ(start_position.numel(), 1);
  CHECK(start_position.scalar_type() == torch::kInt32 ||
        start_position.scalar_type() == torch::kInt64);
  CHECK(!start_position.device().is_cpu());
  const int64_t token_count = kv_steps.size(0);
  const int64_t output_capacity = output.size(0);
  CHECK_EQ(output.sizes(), torch::IntArrayRef({output_capacity, head_dim}));
  CHECK_EQ(output.scalar_type(), kv_steps.scalar_type());
  for (const torch::Tensor& tensor :
       {kv_state, score_state, ape, start_position, output}) {
    CHECK(tensor.is_contiguous());
    CHECK_EQ(tensor.device(), kv_steps.device());
  }
  CHECK_EQ(score_steps.device(), kv_steps.device());
  if (token_count == 0) {
    return output;
  }
  const dim3 block(kCompressDecodeSequenceC4BlockSize);
  const dim3 grid((head_dim + block.x - 1) / block.x);
  const musaStream_t stream = current_dsv4_cache_stream();
  DISPATCH_FLOATING_TYPES(
      kv_steps.scalar_type(), "dsv4_compress_decode_sequence_graph", [&] {
        auto launch = [&](auto position_tag, auto ratio_tag) {
          using Position = decltype(position_tag);
          constexpr int32_t kRatio = decltype(ratio_tag)::value;
          dsv4_compress_decode_sequence_graph_kernel<scalar_t, Position, kRatio>
              <<<grid, block, 0, stream>>>(
                  kv_state.data_ptr<float>(), score_state.data_ptr<float>(),
                  kv_steps.data_ptr<scalar_t>(), kv_steps.stride(0),
                  score_steps.data_ptr<scalar_t>(), score_steps.stride(0),
                  ape.data_ptr<float>(), start_position.data_ptr<Position>(),
                  output.data_ptr<scalar_t>(), token_count, head_dim,
                  output_capacity);
        };
        auto dispatch_ratio = [&](auto position_tag) {
          if (compress_ratio == 4) {
            launch(position_tag, std::integral_constant<int32_t, 4>{});
          } else {
            launch(position_tag, std::integral_constant<int32_t, 128>{});
          }
        };
        if (start_position.scalar_type() == torch::kInt32) {
          dispatch_ratio(int32_t{0});
        } else {
          dispatch_ratio(int64_t{0});
        }
      });
  check_musa_kernel_launch("dsv4 compress decode sequence graph kernel");
  return output;
}

torch::Tensor deepseek_v4_hc_pre_combine(
    const torch::Tensor& x_hc,
    const torch::Tensor& pre,
    const std::optional<torch::Tensor>& output) {
  CHECK(x_hc.defined() && pre.defined())
      << "deepseek_v4_hc_pre_combine expects x_hc and pre.";
  CHECK_EQ(x_hc.dim(), 3)
      << "DeepSeek-V4 hc_pre_combine expects x_hc [tokens, hc_mult, hidden].";
  CHECK_EQ(pre.dim(), 2)
      << "DeepSeek-V4 hc_pre_combine expects pre [tokens, hc_mult].";
  CHECK(x_hc.is_contiguous())
      << "DeepSeek-V4 hc_pre_combine expects contiguous x_hc.";
  CHECK(pre.is_contiguous())
      << "DeepSeek-V4 hc_pre_combine expects contiguous pre.";
  CHECK_EQ(pre.scalar_type(), torch::kFloat32)
      << "DeepSeek-V4 hc_pre_combine expects fp32 pre.";
  CHECK_EQ(pre.device(), x_hc.device());

  const int64_t num_tokens = x_hc.size(0);
  const int64_t hc_mult = x_hc.size(1);
  const int64_t hidden_size = x_hc.size(2);
  CHECK_GT(num_tokens, 0);
  CHECK_GT(hc_mult, 0);
  CHECK_GT(hidden_size, 0);
  CHECK_EQ(pre.size(0), num_tokens);
  CHECK_EQ(pre.size(1), hc_mult);

  torch::Tensor out =
      output.has_value()
          ? output.value()
          : torch::empty({num_tokens, hidden_size}, x_hc.options());
  CHECK(out.defined());
  CHECK_EQ(out.dim(), 2);
  CHECK_EQ(out.size(0), num_tokens);
  CHECK_EQ(out.size(1), hidden_size);
  CHECK_EQ(out.scalar_type(), x_hc.scalar_type());
  CHECK_EQ(out.device(), x_hc.device());
  CHECK(out.is_contiguous())
      << "DeepSeek-V4 hc_pre_combine output must be contiguous.";

  DISPATCH_FLOATING_TYPES(x_hc.scalar_type(), "dsv4_hc_pre_combine", [&] {
    dispatch_dsv4_hc_pre_combine<scalar_t>(
        x_hc, pre, out, num_tokens, hc_mult, hidden_size);
  });
  return out;
}

torch::Tensor deepseek_v4_hc_post(const torch::Tensor& x,
                                  const torch::Tensor& residual,
                                  const torch::Tensor& post,
                                  const torch::Tensor& comb,
                                  const std::optional<torch::Tensor>& output) {
  CHECK(x.defined() && residual.defined() && post.defined() && comb.defined())
      << "deepseek_v4_hc_post expects all inputs.";
  CHECK_GE(residual.dim(), 3);
  CHECK_EQ(x.scalar_type(), residual.scalar_type());
  CHECK_EQ(post.scalar_type(), torch::kFloat32);
  CHECK_EQ(comb.scalar_type(), torch::kFloat32);
  CHECK(x.is_contiguous() && residual.is_contiguous() && post.is_contiguous() &&
        comb.is_contiguous());
  CHECK_EQ(x.device(), residual.device());
  CHECK_EQ(x.device(), post.device());
  CHECK_EQ(x.device(), comb.device());

  const int64_t hc_mult = residual.size(-2);
  const int64_t hidden_size = residual.size(-1);
  const int64_t num_tokens = residual.numel() / (hc_mult * hidden_size);
  CHECK_GT(hc_mult, 0);
  CHECK_LE(hc_mult, 16);
  CHECK_EQ(x.numel(), num_tokens * hidden_size);
  CHECK_EQ(post.numel(), num_tokens * hc_mult);
  CHECK_EQ(comb.numel(), num_tokens * hc_mult * hc_mult);

  torch::Tensor out =
      output.has_value() ? output.value() : torch::empty_like(residual);
  CHECK_EQ(out.sizes(), residual.sizes());
  CHECK_EQ(out.scalar_type(), residual.scalar_type());
  CHECK_EQ(out.device(), residual.device());
  CHECK(out.is_contiguous());
  if (num_tokens == 0) {
    return out;
  }

  const dim3 grid(
      num_tokens * hc_mult,
      (hidden_size + kHcPreCombineBlockSize - 1) / kHcPreCombineBlockSize);
  const dim3 block(kHcPreCombineBlockSize);
  if (false && hc_mult == 4 && residual.scalar_type() == torch::kBFloat16 &&
      num_tokens >= 256 && (hidden_size & 3) == 0 &&
      (reinterpret_cast<uintptr_t>(x.data_ptr()) & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(residual.data_ptr()) & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(out.data_ptr()) & 7) == 0) {
    const dim3 grid_2d(num_tokens, (hidden_size + 511) / 512);
    dsv4_hc_post_2d_h4_vec4_bf16_kernel<<<grid_2d, 128, 0, current_dsv4_cache_stream()>>>(
        x.data_ptr<c10::BFloat16>(),
        residual.data_ptr<c10::BFloat16>(),
        post.data_ptr<float>(),
        comb.data_ptr<float>(),
        out.data_ptr<c10::BFloat16>(),
        hidden_size);
    check_musa_kernel_launch("dsv4_hc_post_2d_h4_vec4_bf16");
    return out;
  }
  DISPATCH_FLOATING_TYPES(residual.scalar_type(), "dsv4_hc_post", [&] {
    if (hc_mult == 4 && true) {
      const dim3 grid_2d(
          num_tokens,
          (hidden_size + kHcPost2DHiddenTile - 1) / kHcPost2DHiddenTile);
      dsv4_hc_post_2d_h4_kernel<scalar_t>
          <<<grid_2d, kHcPost2DBlockSize, 0, current_dsv4_cache_stream()>>>(
              x.data_ptr<scalar_t>(),
              residual.data_ptr<scalar_t>(),
              post.data_ptr<float>(),
              comb.data_ptr<float>(),
              out.data_ptr<scalar_t>(),
              hidden_size);
    } else {
      dsv4_hc_post_kernel<scalar_t>
          <<<grid, block, 0, current_dsv4_cache_stream()>>>(
              x.data_ptr<scalar_t>(),
              residual.data_ptr<scalar_t>(),
              post.data_ptr<float>(),
              comb.data_ptr<float>(),
              out.data_ptr<scalar_t>(),
              hc_mult,
              hidden_size);
    }
  });
  check_musa_kernel_launch("dsv4 kernel");
  return out;
}

namespace {

template <typename scalar_t>
__global__ void dsv4_scale_to_fp32_kernel(const scalar_t* input,
                                          float* output,
                                          int64_t elements,
                                          float scale) {
  for (int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < elements;
       index += gridDim.x * blockDim.x) {
    output[index] = musa_convert_to_float(input[index]) * scale;
  }
}

}  // namespace

torch::Tensor deepseek_v4_scale_to_fp32(
    const torch::Tensor& input,
    double scale,
    const std::optional<torch::Tensor>& output) {
  CHECK(input.defined() && !input.device().is_cpu() && input.is_contiguous());
  CHECK(input.scalar_type() == torch::kFloat32 ||
        input.scalar_type() == torch::kBFloat16 ||
        input.scalar_type() == torch::kFloat16);
  torch::Tensor result =
      output.has_value()
          ? output.value()
          : torch::empty(input.sizes(), input.options().dtype(torch::kFloat32));
  CHECK(result.defined() && result.sizes() == input.sizes() &&
        result.scalar_type() == torch::kFloat32 &&
        result.device() == input.device() && result.is_contiguous());
  constexpr int64_t kThreads = 256;
  const int64_t blocks = std::max<int64_t>(
      1, std::min<int64_t>((input.numel() + kThreads - 1) / kThreads, 1024));
  const auto stream = current_dsv4_cache_stream();
  DISPATCH_FLOATING_TYPES(input.scalar_type(), "dsv4_scale_to_fp32", [&] {
    dsv4_scale_to_fp32_kernel<scalar_t>
        <<<blocks, kThreads, 0, stream>>>(input.data_ptr<scalar_t>(),
                                          result.data_ptr<float>(),
                                          input.numel(),
                                          static_cast<float>(scale));
  });
  check_musa_kernel_launch("dsv4 scale-to-fp32 kernel");
  return result;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v4_hc_pre_metadata(const torch::Tensor& mixes,
                            const torch::Tensor& hc_scale,
                            const torch::Tensor& hc_base,
                            int64_t hc_mult,
                            int64_t sinkhorn_iters,
                            double eps) {
  CHECK(mixes.defined() && hc_scale.defined() && hc_base.defined());
  CHECK_EQ(mixes.dim(), 2);
  CHECK_EQ(mixes.scalar_type(), torch::kFloat32);
  CHECK_EQ(hc_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(hc_base.scalar_type(), torch::kFloat32);
  CHECK(mixes.is_contiguous() && hc_scale.is_contiguous() &&
        hc_base.is_contiguous());
  CHECK_EQ(mixes.device(), hc_scale.device());
  CHECK_EQ(mixes.device(), hc_base.device());
  CHECK_GT(hc_mult, 0);
  CHECK_LE(hc_mult, kHcMaxMult);
  CHECK_GE(sinkhorn_iters, 1);
  CHECK_GE(eps, 0.0);
  CHECK_GE(hc_scale.numel(), 3);
  CHECK_EQ(mixes.size(1), (2 + hc_mult) * hc_mult);
  CHECK_EQ(hc_base.numel(), mixes.size(1));

  const int64_t num_tokens = mixes.size(0);
  auto pre = torch::empty({num_tokens, hc_mult}, mixes.options());
  auto post = torch::empty({num_tokens, hc_mult}, mixes.options());
  auto comb = torch::empty({num_tokens, hc_mult, hc_mult}, mixes.options());
  if (num_tokens == 0) {
    return std::make_tuple(pre, post, comb);
  }
  static const bool warp_metadata =
      util::get_bool_env("XLLM_DSV41_HC_METADATA_WARP", false);
  if (warp_metadata && hc_mult == 4 && num_tokens <= 6) {
    hc_metadata_warp_kernel<<<dim3(static_cast<uint32_t>(num_tokens)),
                              dim3(32),
                              0,
                              current_dsv4_cache_stream()>>>(
        mixes.data_ptr<float>(),
        hc_scale.data_ptr<float>(),
        hc_base.data_ptr<float>(),
        pre.data_ptr<float>(),
        post.data_ptr<float>(),
        comb.data_ptr<float>(),
        sinkhorn_iters,
        static_cast<float>(eps));
  } else {
    dsv4_hc_pre_metadata_kernel<<<dim3(num_tokens),
                                  dim3(kHcMetadataBlockSize),
                                  0,
                                  current_dsv4_cache_stream()>>>(
        mixes.data_ptr<float>(),
        hc_scale.data_ptr<float>(),
        hc_base.data_ptr<float>(),
        pre.data_ptr<float>(),
        post.data_ptr<float>(),
        comb.data_ptr<float>(),
        hc_mult,
        sinkhorn_iters,
        static_cast<float>(eps));
  }
  check_musa_kernel_launch("dsv4 kernel");
  return std::make_tuple(pre, post, comb);
}

}  // namespace xllm::kernel::musa
