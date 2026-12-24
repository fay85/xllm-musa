/* Copyright 2026 The xLLM Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    https://github.com/xLLM-AI/xllm/blob/main/LICENSE
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once
#include <cnrt.h>

#include <cstdint>

#include "kernels/mlu/bangc/src/common/qsa_types.h"

namespace xllm::kernel::mlu::bangc {
// Shared Host/Device scratch bounds; these are capacities, not model
// dimensions.
inline constexpr int32_t kQsaProjectionMaxDim = 256;
inline constexpr int32_t kQsaProjectionRopeChunkElements =
    4 * kQsaProjectionMaxDim;
inline constexpr int32_t kQsaProjectionRopeScratchPlanes = 3;
inline constexpr int32_t kQsaProjectionRopeScratchBytes =
    kQsaProjectionRopeScratchPlanes * kQsaProjectionRopeChunkElements *
    sizeof(float);

inline constexpr int32_t kShortSplitMaxClusters = 16;
inline constexpr int32_t kShortSplitMaxCoresPerCluster = 4;
inline constexpr int32_t kShortSplitMaxTotalCores =
    kShortSplitMaxClusters * kShortSplitMaxCoresPerCluster;
inline constexpr int32_t kShortSplitMaxSlicesPerCore = 4;
inline constexpr int32_t kShortSplitMaxSliceFeatures = 128;
inline constexpr int32_t kShortClusterMaxSramFeatures = 352;

inline constexpr uint8_t kSliceFlagWriteIndexRope = 1u << 0;

struct ShortSlice {
  int16_t head_id;      // -1 if unused
  uint16_t feat_start;  // starting feature within head
  uint16_t feat_len;    // feature count (multiple of 32, <= 128)
  uint8_t norm_group;   // 0 = raw; 1..2 = intra-cluster norm group
  uint8_t group_mask;   // bitmask of cores in cluster sharing norm_group
  uint8_t flags;        // kSliceFlagWriteIndexRope
  uint8_t pad;
};

struct ShortSplitPlan {
  ShortSlice slices[kShortSplitMaxTotalCores][kShortSplitMaxSlicesPerCore];
  uint8_t slice_count[kShortSplitMaxTotalCores];
  uint8_t cluster_has_norm[kShortSplitMaxClusters];
  int32_t num_clusters;
  int32_t cores_per_cluster;
};

// Cluster-level plan for 65 <= T < 224: each cluster's MPU streams weights
// once from GDRAM -> SRAM while all 4 IPUs share those weights over disjoint
// row blocks (<= 64 rows/IPU, whole K=2560 in WRAM).
struct ShortClusterPlan {
  ShortSlice slices[kShortSplitMaxClusters][kShortSplitMaxSlicesPerCore];
  uint8_t slice_count[kShortSplitMaxClusters];
  int32_t num_clusters;
  int32_t cores_per_cluster;
};

struct QsaProjectionParams {
  View input, qkv_weight, index_weight, cosine, sine, slots;
  View key_cache, value_cache, index_cache;
  const float* q_gamma;
  const float* k_gamma;
  const float* iq_gamma;
  const float* qkv_weight_scale;
  const float* qkv_input_smooth;
  void* query;
  void* gate;
  void* index_query;
  int64_t rows;
  int64_t hidden;
  int64_t cache_pages;
  int32_t q_heads;
  int32_t kv_heads;
  int32_t index_heads;
  int32_t dim;
  int32_t index_dim;
  int32_t rotary_dim;
  int32_t page_size;
  int32_t page_shift;  // -1 selects division for a non-power-of-two page.
  float eps;
  bool prepare_index_query;
  bool dense_cache;
  bool qkv_quantized;
};
void launch_qsa_projection(cnrtQueue_t queue,
                           const QsaProjectionParams& p,
                           int32_t cores,
                           int32_t clusters,
                           int32_t sram_bytes,
                           int32_t wram_bytes,
                           int32_t nram_bytes);

bool launch_qsa_decode_projection(cnrtQueue_t queue,
                                  const QsaProjectionParams& p);
enum class QsaCpHeads : int32_t { CACHE = 1, LOCAL = 2 };
void launch_qsa_cp_projection(cnrtQueue_t queue,
                              const QsaProjectionParams& p,
                              QsaCpHeads heads);
void launch_qsa_cp_restore(cnrtQueue_t queue,
                           const void* gathered,
                           const int64_t* restore,
                           const int32_t* slots,
                           void* key,
                           void* value,
                           void* index,
                           int32_t rows,
                           int32_t capacity);
void launch_qsa_index_query(cnrtQueue_t queue,
                            int64_t rows,
                            int64_t query_row_stride,
                            const void* query,
                            const float* scale,
                            const void* cos,
                            const void* sin,
                            float eps,
                            void* out);

}  // namespace xllm::kernel::mlu::bangc
