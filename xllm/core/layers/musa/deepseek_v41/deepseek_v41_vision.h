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

#include <torch/torch.h>

#include <cstdint>
#include <mutex>
#include <deque>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/framework/model_context.h"
#include <memory>
#include <optional>
#include "core/framework/parallel_state/process_group.h"
#include <musa_runtime.h>

#include "core/framework/state_dict/state_dict.h"
#include "core/platform/musa/musa_graph_handle.h"

namespace xllm::layer {

// Replicated MUSA ViT and spatial aligner for DeepSeek-V4.1-Flash.
// Batches linear projections, norms, RoPE, and same-length SDPA buckets across
// all images in a forward call, and vectorizes the row-pair interleave layout.
// Outputs only non-pad image-block rows; compressor-alignment pads retain
// their language-model token embeddings.
class DeepseekV41VisionImpl final : public torch::nn::Module {
 public:
  explicit DeepseekV41VisionImpl(const ModelContext& context);

  void load_state_dict(const StateDict& state);
  void verify_loaded_weights() const;

  // Encodes a packed multi-image batch `[sum(n_h * n_w), patch_area]` (or 4D)
  // with per-image spatial grids `[num_images, >=2]` (last two cols: n_h, n_w).
  // Returns one `[2 + h * (w + 1), projection_dim]` tensor per image.
  std::vector<torch::Tensor> encode(const torch::Tensor& pixels,
                                    const torch::Tensor& image_grid) const;
  std::vector<torch::Tensor> encode_images(
      const std::vector<torch::Tensor>& pixel_list,
      const torch::Tensor& image_grid) const;

  // Single-image convenience entry point matching the reference signature.
  torch::Tensor forward(const torch::Tensor& patches,
                        int64_t n_h,
                        int64_t n_w) const;

 private:
  void add_weight(const std::string& name,
                  std::vector<int64_t> shape,
                  bool use_fp32 = false);

  torch::Tensor rms_norm(const torch::Tensor& x,
                         const torch::Tensor& weight) const;

  std::pair<torch::Tensor, torch::Tensor> get_rope_cos_sin(int64_t n_h,
                                                           int64_t n_w) const;

  torch::Tensor get_interleave_indices(int64_t h, int64_t w) const;
  torch::Tensor get_special_tokens() const;
  torch::Tensor align_single_image(const torch::Tensor& vit_feat,
                                   int64_t n_h,
                                   int64_t n_w,
                                   const torch::Tensor& special_tokens,
                                   const torch::Tensor& interleave_idx) const;
  torch::Tensor vision_align_single(const torch::Tensor& patches,
                                    int64_t n_h,
                                    int64_t n_w,
                                    bool use_tp2) const;

  torch::Tensor vision_forward_batch(
      const torch::Tensor& patches,
      const std::vector<std::pair<int64_t, int64_t>>& grids) const;

  torch::Tensor compute_packed_sdpa(
      const torch::Tensor& q,
      const torch::Tensor& k,
      const torch::Tensor& v,
      const std::vector<int64_t>& lengths) const;

  struct VitGraphEntry {
    torch::Tensor static_patches;
    torch::Tensor pinned_host_patches;
    torch::Tensor static_out;
    torch::Tensor rope_cos;
    torch::Tensor rope_sin;
    torch::Tensor interleave_idx;
    torch::Tensor special_tokens;
    musaEvent_t h2d_done_event = nullptr;
    bool h2d_event_recorded = false;
    std::unique_ptr<MusaGraphHandle> graph;

    ~VitGraphEntry() {
      if (h2d_done_event != nullptr) {
        musaEventDestroy(h2d_done_event);
        h2d_done_event = nullptr;
      }
    }
  };
  torch::Tensor vision_forward_batch_impl(
      const torch::Tensor& patches,
      const std::vector<std::pair<int64_t, int64_t>>& grids,
      const torch::Tensor& pinned_cos = {},
      const torch::Tensor& pinned_sin = {}) const;

  struct Tp2LayerWeights {
    torch::Tensor wqkv_w;
    torch::Tensor wqkv_b;
    torch::Tensor wo_w;
    torch::Tensor w1_w;
    torch::Tensor w2_w;
  };
  void ensure_tp2_weights_locked() const;
  torch::Tensor vision_forward_batch_tp2_impl(
      const torch::Tensor& patches,
      const std::vector<std::pair<int64_t, int64_t>>& grids,
      const torch::Tensor& pinned_cos = {},
      const torch::Tensor& pinned_sin = {}) const;
  torch::Tensor vision_forward_batch_tp2(
      const torch::Tensor& patches,
      const std::vector<std::pair<int64_t, int64_t>>& grids) const;
  mutable bool tp2_weights_ready_ = false;
  mutable std::vector<Tp2LayerWeights> tp2_layers_;
  struct VitFp8LayerWeights {
    torch::Tensor wqkv_fp8_t;
    torch::Tensor wqkv_sc;
    torch::Tensor w1_fp8_t;
    torch::Tensor w1_sc;
    torch::Tensor w2_fp8_t;
    torch::Tensor w2_sc;
  };
  void ensure_vit_fp8_weights_locked() const;
  mutable bool vit_fp8_ready_ = false;
  mutable std::vector<VitFp8LayerWeights> vit_fp8_layers_;

  ModelArgs args_;
  torch::TensorOptions options_;
  ProcessGroup* tp_group_ = nullptr;
  std::unordered_map<std::string, torch::Tensor> weights_;
  std::unordered_set<std::string> loaded_;

  // Cached per-shape 2D RoPE (cos, sin) and row-pair interleave gather tables.
  mutable std::mutex cache_mutex_;
  mutable std::unordered_map<uint64_t, std::pair<torch::Tensor, torch::Tensor>>
      rope_cache_;
  mutable std::unordered_map<uint64_t, torch::Tensor> interleave_cache_;
  mutable torch::Tensor special_tokens_cache_;
  mutable std::mutex vit_graph_mutex_;
  mutable std::unordered_map<uint64_t, std::unique_ptr<VitGraphEntry>>
      vit_graph_cache_;
  mutable std::optional<c10::musa::MUSAStream> vit_capture_stream_;
  mutable std::optional<at::musa::MempoolId_t> vit_graph_pool_;

  struct VitEmbKey {
    int64_t h;
    int64_t w;
    uint64_t hash1;
    uint64_t hash2;
    bool operator==(const VitEmbKey& o) const {
      return h == o.h && w == o.w && hash1 == o.hash1 && hash2 == o.hash2;
    }
  };
  struct VitEmbKeyHash {
    size_t operator()(const VitEmbKey& k) const {
      uint64_t v = k.hash1 ^ (k.hash2 * 0x9e3779b97f4a7c15ULL);
      v ^= static_cast<uint64_t>(k.h) * 0xbf58476d1ce4e5b9ULL;
      v ^= static_cast<uint64_t>(k.w) * 0x94d049bb133111ebULL;
      return static_cast<size_t>(v);
    }
  };
  mutable std::mutex vit_emb_cache_mutex_;
  mutable std::unordered_map<VitEmbKey, torch::Tensor, VitEmbKeyHash> vit_emb_cache_;
  mutable std::deque<VitEmbKey> vit_emb_fifo_;
};
TORCH_MODULE(DeepseekV41Vision);

}  // namespace xllm::layer
