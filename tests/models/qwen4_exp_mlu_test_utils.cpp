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

// Model-level regression test for Qwen4Exp (Qwen3.8-Flash-Next) on MLU.
//
// A three-layer model with random but deterministic weights runs through eager
// prefill/decode, decode graph capture and replay, speculative verification and
// the MTP draft head, at tensor parallel sizes 1, 2, 4 and 8. Every step is
// guarded against hidden-state numbers hard-coded in this file.
//
// Layer 0 is a gated delta net, layer 1 a gated delta net with per-layer
// embeddings, and layer 2 a sparse QSA attention with its indexer. Each layer
// also carries a fused MoE with one shared expert and the two hyper-connection
// read/inject blocks, and the model ends in the hyper-connection mixer.
//
// Kept at the dimensions of /ds_models/Qwen3.8-Flash-Next/config.json, because
// kernels select fast paths on them or because the layout requires them:
// head_dim 256 with partial_rotary_factor 0.25, indexer_head_dim 128 (which
// must equal twice the rotary width so the pooled index cache is usable),
// indexer_budget 2048 and compress_ratio 4, the 128-wide linear key/value
// heads, both convolution kernels, the n-gram width, hc_count 4 and
// num_key_value_heads 2 (so TP 4 and 8 replicate KV heads instead of splitting
// them).
//
// Reduced to bound the cost, and therefore not covered: hidden_size 2560 ->
// 512, 48 layers -> 3, vocab_size 248320 -> 1024, 24 attention heads -> 8,
// linear key/value heads 16/48 -> 8/16, 512 experts of width 640 -> 8 of width
// 64, hc_lowrank 320 -> 32, and 128 n-gram embedding shards of 2500012 rows ->
// 2 shards of 64 rows. The vision tower, the multimodal processors and the
// MRoPE position streams are not exercised; nor is the scheduler, sampling or
// quantization.
//
// Ranks fork before this process touches an MLU, each one taking the device of
// its own rank and joining a real CNCL tensor-parallel group over loopback.
//
// The expected numbers below were collected on MLU by running with an empty
// baseline table, which prints a paste-ready replacement. They are tied to this
// device generation and to the kernel versions in use.

#include "models/qwen4_exp_mlu_test_utils.h"

#include <glog/logging.h>
#include <gtest/gtest.h>
#include <sys/wait.h>
#include <torch/serialize.h>
#include <torch/torch.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/kv_cache/kv_cache.h"
#include "core/framework/model/causal_lm.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/model/model_output.h"
#include "core/framework/model_context.h"
#include "core/framework/model_loader.h"
#include "core/framework/parallel_state/parallel_args.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/framework/quant_args.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/platform/device.h"
#include "core/platform/platform.h"
#include "core/runtime/mlu_graph_executor_impl.h"
#include "core/runtime/options.h"
#include "core/triton_jit/include/jit_kernel.h"
#include "core/util/net.h"
#include "framework/kv_cache/kv_cache_estimation.h"
#include "models/llm/mlu/qwen4_exp.h"

namespace xllm::mlu::model {
namespace {

// Production dimensions; see the file comment.
constexpr int64_t kHeadDim = 256;
constexpr float kPartialRotaryFactor = 0.25f;
constexpr int64_t kRotaryDim = 64;
constexpr int64_t kNumKvHeads = 2;
constexpr int64_t kQsaHeadDim = 128;
constexpr int64_t kIndexNumHeads = 4;
constexpr int64_t kIndexHeadDim = kQsaHeadDim + 2 * kRotaryDim;
constexpr int64_t kIndexKpool = 4;
constexpr int64_t kIndexTopk = 2048;
constexpr int64_t kLinearHeadDim = 128;
constexpr int64_t kConvKernel = 4;
constexpr int64_t kPleConvKernel = 4;
constexpr int64_t kNgramSize = 3;
constexpr int64_t kHeadsPerNgram = 8;
constexpr int64_t kHcMult = 4;
constexpr float kRmsNormEps = 1e-6f;
constexpr float kRopeTheta = 1e7f;

// Reduced dimensions; see the file comment. Every one of hidden_size,
// vocab_size, n_heads, the linear head counts and moe_intermediate_size must
// stay divisible by the largest tensor parallel size under test.
constexpr int64_t kHiddenSize = 512;
constexpr int64_t kNumLayers = 3;
constexpr int64_t kVocabSize = 1024;
constexpr int64_t kNumHeads = 8;
constexpr int64_t kLinearKeyHeads = 8;
constexpr int64_t kLinearValueHeads = 16;
constexpr int64_t kNumExperts = 8;
constexpr int64_t kExpertsPerToken = 4;
constexpr int64_t kMoeIntermediateSize = 64;
constexpr int64_t kHcLowrank = 32;
constexpr int64_t kNgramShards = 2;
constexpr int64_t kNgramShardRows = 64;
constexpr int32_t kEosTokenId = 7;

// (ngram_size - 1) * heads_per_ngram hashed columns make up one embedding row.
constexpr int64_t kNgramColumns = (kNgramSize - 1) * kHeadsPerNgram;
constexpr int64_t kPleEmbedDim = kHiddenSize;
constexpr int64_t kNgramShardCols = kPleEmbedDim / kNgramColumns;

constexpr int64_t kKeyChannels = kLinearKeyHeads * kLinearHeadDim;
constexpr int64_t kValueChannels = kLinearValueHeads * kLinearHeadDim;
constexpr int64_t kConvChannels = 2 * kKeyChannels + kValueChannels;
constexpr int64_t kResidualWidth = kHcMult * kHiddenSize;

constexpr int64_t kBlockSize = 16;
constexpr int64_t kMaxPositionEmbeddings = 32768;

// Page 0 and linear-state slot 0 stay zeroed so that padded block-table
// columns, which the graph input buffer fills with zeros, never alias live
// history.
constexpr int64_t kReservedPages = 1;
constexpr int64_t kReservedStateSlots = 1;

constexpr uint64_t kWeightSeed = 0x5157454e34455850ULL;

constexpr double kTolerance = 1e-3;
constexpr double kBaselineTolerance = 0.01078776707842206;
constexpr int64_t kNumSamples = 12;

constexpr int32_t kExitSkip = 77;
constexpr int32_t kExitMismatch = 1;
constexpr uint32_t kChildTimeoutSeconds = 1800;

using Weights = std::unordered_map<std::string, torch::Tensor>;

// A child must never unwind back into GTest and fork the remaining suite.
[[noreturn]] void exit_child(const std::function<int32_t()>& body) {
  try {
    ::_exit(body());
  } catch (const std::exception& error) {
    LOG(ERROR) << "Test child failed: " << error.what();
  } catch (...) {
    LOG(ERROR) << "Test child failed with an unknown exception";
  }
  ::_exit(kExitMismatch);
}

uint64_t fnv1a64(const std::string& text) {
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (const char character : text) {
    hash ^= static_cast<uint8_t>(character);
    hash *= 0x100000001b3ULL;
  }
  return hash;
}

uint64_t splitmix64(uint64_t& state) {
  state += 0x9e3779b97f4a7c15ULL;
  uint64_t value = state;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

// Every tensor is a pure function of its key, so each rank derives identical
// full weights on the CPU regardless of creation order, device or world size.
torch::Tensor uniform_tensor(const std::string& key,
                             std::vector<int64_t> shape,
                             float low,
                             float high,
                             torch::ScalarType dtype) {
  torch::Tensor values = torch::empty(shape, torch::kFloat32);
  float* data = values.data_ptr<float>();
  const int64_t count = values.numel();
  uint64_t state = fnv1a64(key) ^ kWeightSeed;
  const float span = high - low;
  for (int64_t index = 0; index < count; ++index) {
    const float unit =
        static_cast<float>(splitmix64(state) >> 40) * (1.0f / 16777216.0f);
    data[index] = low + span * unit;
  }
  return values.to(dtype);
}

class WeightBuilder final {
 public:
  void add(const std::string& key, const torch::Tensor& tensor) {
    const bool inserted = weights_.emplace(key, tensor).second;
    CHECK(inserted) << "Duplicate weight key: " << key;
  }
  void add_uniform(const std::string& key,
                   std::vector<int64_t> shape,
                   float low,
                   float high) {
    add(key,
        uniform_tensor(key, std::move(shape), low, high, torch::kBFloat16));
  }
  // Unquantized BF16 projection with weights of magnitude ~0.01.
  void add_linear(const std::string& key,
                  int64_t out_features,
                  int64_t in_features) {
    add_uniform(key, {out_features, in_features}, /*low=*/-0.02f, 0.02f);
  }
  void add_norm(const std::string& key, int64_t width) {
    add_uniform(key, {width}, /*low=*/-0.1f, 0.1f);
  }
  Weights release() { return std::move(weights_); }

 private:
  Weights weights_;
};

void add_hyper_connection(WeightBuilder& builder, const std::string& prefix) {
  builder.add_norm(prefix + "hc_norm.weight", kResidualWidth);
  builder.add_linear(
      prefix + "input_mix_weight_down.weight", kHcLowrank, kResidualWidth);
  builder.add_linear(
      prefix + "input_mix_weight_up.weight", kResidualWidth, kHcLowrank);
  builder.add_linear(
      prefix + "block_inject_weight.weight", kHcMult, kResidualWidth);
}

void add_moe(WeightBuilder& builder, const std::string& prefix) {
  // Fused three-dimensional expert weights, gate first then up.
  builder.add_uniform(prefix + "experts.gate_up_proj",
                      {kNumExperts, 2 * kMoeIntermediateSize, kHiddenSize},
                      /*low=*/-0.02f,
                      0.02f);
  builder.add_uniform(prefix + "experts.down_proj",
                      {kNumExperts, kHiddenSize, kMoeIntermediateSize},
                      /*low=*/-0.02f,
                      0.02f);
  builder.add_linear(prefix + "gate.weight", kNumExperts, kHiddenSize);
  builder.add_linear(prefix + "shared_expert.gate_proj.weight",
                     kMoeIntermediateSize,
                     kHiddenSize);
  builder.add_linear(prefix + "shared_expert.up_proj.weight",
                     kMoeIntermediateSize,
                     kHiddenSize);
  builder.add_linear(prefix + "shared_expert.down_proj.weight",
                     kHiddenSize,
                     kMoeIntermediateSize);
  builder.add_linear(prefix + "shared_expert_gate.weight", 1, kHiddenSize);
}

void add_gated_delta_net(WeightBuilder& builder, const std::string& prefix) {
  builder.add_uniform(prefix + "conv1d.weight",
                      {kConvChannels, 1, kConvKernel},
                      /*low=*/-0.2f,
                      0.2f);
  builder.add_linear(prefix + "in_proj_qkv.weight", kConvChannels, kHiddenSize);
  builder.add_linear(prefix + "in_proj_z.weight", kValueChannels, kHiddenSize);
  builder.add_linear(
      prefix + "in_proj_b.weight", kLinearValueHeads, kHiddenSize);
  builder.add_linear(
      prefix + "in_proj_a.weight", kLinearValueHeads, kHiddenSize);
  builder.add_uniform(
      prefix + "dt_bias", {kLinearValueHeads}, /*low=*/-0.2f, 0.2f);
  builder.add_uniform(
      prefix + "A_log", {kLinearValueHeads}, /*low=*/-0.2f, 0.2f);
  builder.add_norm(prefix + "norm.weight", kLinearHeadDim);
  builder.add_linear(prefix + "out_proj.weight", kHiddenSize, kValueChannels);
}

void add_qsa(WeightBuilder& builder, const std::string& prefix) {
  // q_proj packs the query and its output gate.
  builder.add_linear(
      prefix + "q_proj.weight", 2 * kNumHeads * kHeadDim, kHiddenSize);
  builder.add_linear(
      prefix + "k_proj.weight", kNumKvHeads * kHeadDim, kHiddenSize);
  builder.add_linear(
      prefix + "v_proj.weight", kNumKvHeads * kHeadDim, kHiddenSize);
  builder.add_linear(
      prefix + "o_proj.weight", kHiddenSize, kNumHeads * kHeadDim);
  builder.add_norm(prefix + "q_norm.weight", kHeadDim);
  builder.add_norm(prefix + "k_norm.weight", kHeadDim);
  builder.add_linear(prefix + "indexer.index_qk_proj.weight",
                     kIndexNumHeads * kQsaHeadDim + kQsaHeadDim,
                     kHiddenSize);
  builder.add_norm(prefix + "indexer.q_layernorm.weight", kQsaHeadDim);
  builder.add_norm(prefix + "indexer.k_layernorm.weight", kQsaHeadDim);
}

void add_ple(WeightBuilder& builder, const std::string& prefix) {
  builder.add_linear(prefix + "key_proj.weight", kResidualWidth, kPleEmbedDim);
  builder.add_linear(prefix + "value_proj.weight", kHiddenSize, kPleEmbedDim);
  builder.add_norm(prefix + "norm_key.weight", kResidualWidth);
  builder.add_norm(prefix + "norm_query.weight", kResidualWidth);
  builder.add_norm(prefix + "norm_conv.weight", kResidualWidth);
  builder.add_uniform(prefix + "conv1d.weight",
                      {kResidualWidth, 1, kPleConvKernel},
                      /*low=*/-0.2f,
                      0.2f);
  const std::string embedding = prefix + "ple_embedding.";
  builder.add(embedding + "layer_multipliers",
              torch::tensor({1, 1000003, 1000033}, torch::kLong));
  // Hashes stay inside the shard table: id = mixed % size + offset, and the
  // offsets alternate so that both shards are addressed.
  std::vector<int64_t> sizes(kNgramColumns, kNgramShardRows);
  std::vector<int64_t> offsets;
  offsets.reserve(kNgramColumns);
  for (int64_t head = 0; head < kNgramColumns; ++head) {
    offsets.emplace_back((head % kNgramShards) * kNgramShardRows);
  }
  builder.add(embedding + "ngram_heads_vocab_sizes",
              torch::tensor(sizes, torch::kLong));
  builder.add(embedding + "ngram_heads_offsets",
              torch::tensor(offsets, torch::kLong));
  for (int64_t shard = 0; shard < kNgramShards; ++shard) {
    builder.add_uniform(embedding + "ngram_embedding.shard_" +
                            std::to_string(shard) + ".weight",
                        {kNgramShardRows, kNgramShardCols},
                        /*low=*/-1.0f,
                        1.0f);
  }
}

ModelArgs make_model_args() {
  ModelArgs args;
  args.model_type("qwen4_exp");
  args.dtype("bfloat16");
  args.hidden_size(kHiddenSize);
  args.hidden_act("silu");
  args.n_layers(kNumLayers);
  args.layer_types({"linear_attention", "linear_attention", "full_attention"});
  args.full_attention_interval(4);
  args.vocab_size(kVocabSize);
  args.n_heads(kNumHeads);
  args.n_kv_heads(kNumKvHeads);
  args.head_dim(kHeadDim);
  args.partial_rotary_factor(kPartialRotaryFactor);
  args.rope_theta(kRopeTheta);
  args.rope_scaling_mrope_section({11, 11, 10});
  args.rope_scaling_mrope_interleaved(true);
  args.max_position_embeddings(kMaxPositionEmbeddings);
  args.rms_norm_eps(kRmsNormEps);
  args.attention_bias(false);
  args.tie_word_embeddings(false);
  args.eos_token_id(kEosTokenId);

  args.hc_mult(static_cast<int32_t>(kHcMult));

  args.ple_layer_ids({2});
  args.ngram_size(kNgramSize);
  args.heads_per_ngram(kHeadsPerNgram);
  args.split_ngram_parts(kNgramShards);
  args.ple_conv_kernel_size(kPleConvKernel);

  args.qsa_head_dim(kQsaHeadDim);
  args.index_n_heads(static_cast<int32_t>(kIndexNumHeads));
  args.index_head_dim(static_cast<int32_t>(kIndexHeadDim));
  args.index_topk(static_cast<int32_t>(kIndexTopk));
  args.index_kpool(static_cast<int32_t>(kIndexKpool));
  args.index_kpool_compress(false);
  args.index_share_for_mtp_iteration(false);

  args.linear_num_key_heads(kLinearKeyHeads);
  args.linear_num_value_heads(static_cast<int32_t>(kLinearValueHeads));
  args.linear_key_head_dim(static_cast<int32_t>(kLinearHeadDim));
  args.linear_value_head_dim(static_cast<int32_t>(kLinearHeadDim));
  args.linear_conv_kernel_dim(static_cast<int32_t>(kConvKernel));
  args.linear_output_gate("sigmoid");
  args.mamba_ssm_dtype("float32");

  args.num_experts(static_cast<int32_t>(kNumExperts));
  args.n_routed_experts(static_cast<int32_t>(kNumExperts));
  args.n_shared_experts(1);
  args.num_experts_per_tok(static_cast<int32_t>(kExpertsPerToken));
  args.moe_intermediate_size(static_cast<int32_t>(kMoeIntermediateSize));
  args.shared_expert_intermediate_size(
      static_cast<int32_t>(kMoeIntermediateSize));
  args.norm_topk_prob(true);
  args.scoring_func("softmax");
  args.topk_method("");
  args.n_group(-1);
  args.topk_group(0);
  args.routed_scaling_factor(1.0f);

  args.num_nextn_predict_layers(1);
  return args;
}

Weights make_weights(const torch::Device& device, const ModelArgs& args) {
  const bool mtp = args.model_type() == "qwen4_exp_mtp";
  WeightBuilder builder;
  const std::string model = "model.language_model.";
  builder.add_uniform(model + "embed_tokens.weight",
                      {kVocabSize, kHiddenSize},
                      /*low=*/-1.5f,
                      1.5f);
  builder.add_linear("lm_head.weight", kVocabSize, kHiddenSize);

  const std::string root = mtp ? "mtp." : model;
  const std::string mixer = root + "hyper_connection_mixer.";
  builder.add_norm(mixer + "hc_norm.weight", kResidualWidth);
  builder.add_linear(
      mixer + "input_mix_weight_down.weight", kHcLowrank, kResidualWidth);
  builder.add_linear(
      mixer + "input_mix_weight_up.weight", kResidualWidth, kHcLowrank);
  if (mtp) {
    builder.add_norm(root + "pre_fc_norm_embedding.weight", kHiddenSize);
    builder.add_norm(root + "pre_fc_norm_hidden.weight", kResidualWidth);
    builder.add_linear(root + "fc_embedding.weight", kHiddenSize, kHiddenSize);
    builder.add_linear(root + "fc_hidden.weight", kHiddenSize, kHiddenSize);
  }

  for (int64_t layer = 0; layer < args.n_layers(); ++layer) {
    const std::string prefix = root + "layers." + std::to_string(layer) + ".";
    add_hyper_connection(builder, prefix + "attn_hyper_connection.");
    add_hyper_connection(builder, prefix + "mlp_hyper_connection.");
    add_moe(builder, prefix + "mlp.");
    if (args.layer_types()[layer] == "linear_attention") {
      add_gated_delta_net(builder, prefix + "linear_attn.");
    } else {
      add_qsa(builder, prefix + "self_attn.");
    }
    if (std::find(args.ple_layer_ids().begin(),
                  args.ple_layer_ids().end(),
                  layer + 1) != args.ple_layer_ids().end()) {
      add_ple(builder, prefix + "ple.");
    }
  }

  Weights weights = builder.release();
  for (auto& [key, tensor] : weights) {
    // The n-gram embedding shards are borrowed on the host by production code.
    if (key.find("ple_embedding.") == std::string::npos) {
      tensor = tensor.to(device);
    }
  }
  return weights;
}

class RandomWeightLoader final : public ModelLoader {
 public:
  RandomWeightLoader(const ModelArgs& args, Weights weights) {
    args_ = args;
    dicts_.emplace_back(std::make_unique<StateDict>(std::move(weights)));
  }
  std::unique_ptr<Tokenizer> tokenizer() const override { return nullptr; }
  std::vector<std::unique_ptr<StateDict>>& get_state_dicts() override {
    return dicts_;
  }
  std::string model_weights_path() const override { return "<random>"; }

 private:
  std::vector<std::unique_ptr<StateDict>> dicts_;
};

class CountingQwen4 final : public CausalLMImpl<Qwen4ExpForCausalLM> {
 public:
  using CausalLMImpl<Qwen4ExpForCausalLM>::CausalLMImpl;
  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& caches,
                      const ModelInputParams& params) override {
    ++calls_;
    return CausalLMImpl<Qwen4ExpForCausalLM>::forward(
        tokens, positions, caches, params);
  }
  int64_t calls_ = 0;
};

std::vector<KVCache> make_caches(const ModelArgs& args,
                                 int32_t tp,
                                 int64_t pages,
                                 int64_t state_slots,
                                 int64_t stride,
                                 const torch::TensorOptions& options) {
  std::vector<KVCache> caches;
  caches.reserve(args.n_layers());
  const int64_t channels =
      args.linear_num_key_heads() * args.linear_key_head_dim() * 2 +
      args.linear_num_value_heads() * args.linear_value_head_dim();
  for (int32_t layer = 0; layer < args.n_layers(); ++layer) {
    if (args.layer_types()[layer] != "linear_attention") {
      const int64_t heads =
          std::max<int64_t>(1, args.n_kv_heads().value() / tp);
      caches.emplace_back(IndexedKVCacheTensors{
          KVCacheTensors{
              torch::zeros({pages, heads, kBlockSize, args.head_dim()},
                           options),
              torch::zeros({pages, heads, kBlockSize, args.head_dim()},
                           options)},
          torch::zeros({pages, 1, kBlockSize, args.index_head_dim()},
                       options)});
      continue;
    }
    caches.emplace_back(LinearAttentionKVCacheTensors{
        torch::zeros({state_slots,
                      args.linear_conv_kernel_dim() + stride - 2,
                      channels / tp},
                     options),
        torch::zeros({state_slots * stride,
                      args.linear_num_value_heads() / tp,
                      args.linear_key_head_dim(),
                      args.linear_value_head_dim()},
                     options.dtype(torch::kFloat32))});
  }
  KVCacheCreateOptions create_options;
  create_options.device(options.device()).dtype(options.dtype().toScalarType());
  allocate_request_states(
      caches,
      model_request_state_specs(
          args,
          options.dtype().toScalarType(),
          SpeculativeConfig::get_instance().num_speculative_tokens()),
      state_slots,
      create_options);
  return caches;
}

struct StepPlan {
  std::vector<int32_t> query_lens;
  std::vector<int32_t> total_lens;
  bool prefill = false;
  int32_t accepted = 0;  // non-zero marks a speculative verification step
};

// One KV page range per sequence, wide enough for the longest history.
int64_t pages_per_sequence(int64_t max_total) {
  return (max_total + kBlockSize - 1) / kBlockSize;
}

ModelInputParams make_params(const StepPlan& step,
                             int64_t table_columns,
                             int64_t sequence_pages,
                             const torch::TensorOptions& options) {
  const auto ints = options.dtype(torch::kInt32);
  const int32_t sequences = static_cast<int32_t>(step.query_lens.size());
  ModelInputParams params;
  params.meta.num_sequences = sequences;
  params.meta.q_max_seq_len =
      *std::max_element(step.query_lens.begin(), step.query_lens.end());
  params.meta.kv_max_seq_len =
      *std::max_element(step.total_lens.begin(), step.total_lens.end());
  params.meta.batch_forward_type =
      step.prefill ? BatchForwardType::PREFILL : BatchForwardType::DECODE;
  // Cumulative offsets on both sides. The graph layout requires the host
  // vectors in this form, and request_lengths() accepts it.
  std::vector<int32_t> query_offsets{0};
  std::vector<int32_t> total_offsets{0};
  query_offsets.reserve(sequences + 1);
  total_offsets.reserve(sequences + 1);
  for (int32_t seq = 0; seq < sequences; ++seq) {
    query_offsets.emplace_back(query_offsets.back() + step.query_lens[seq]);
    total_offsets.emplace_back(total_offsets.back() + step.total_lens[seq]);
  }
  params.attention.host.q_seq_lens = query_offsets;
  params.attention.host.kv_seq_lens = total_offsets;
  params.attention.device.q_seq_lens = torch::tensor(query_offsets, ints);
  params.attention.device.q_cu_seq_lens = params.attention.device.q_seq_lens;
  params.attention.device.kv_seq_lens = torch::tensor(total_offsets, ints);

  // Unused columns stay zero, matching what the graph input buffer writes.
  // Page 0 is reserved, so padding never aliases live history.
  std::vector<int32_t> table(sequences * table_columns, 0);
  std::vector<int32_t> slots;
  slots.reserve(query_offsets.back());
  for (int32_t seq = 0; seq < sequences; ++seq) {
    const int64_t first_page = kReservedPages + seq * sequence_pages;
    const int64_t used = pages_per_sequence(step.total_lens[seq]);
    CHECK_LE(used, table_columns);
    CHECK_LE(used, sequence_pages);
    for (int64_t page = 0; page < used; ++page) {
      table[seq * table_columns + page] =
          static_cast<int32_t>(first_page + page);
    }
    const int32_t begin = step.total_lens[seq] - step.query_lens[seq];
    for (int32_t token = begin; token < step.total_lens[seq]; ++token) {
      const int64_t page = first_page + token / kBlockSize;
      slots.emplace_back(
          static_cast<int32_t>(page * kBlockSize + token % kBlockSize));
    }
  }
  params.attention.device.block_tables =
      torch::tensor(table, ints).reshape({sequences, table_columns});
  params.attention.device.new_cache_slots = torch::tensor(slots, ints);

  // Reserve linear-state slot 0, then give each sequence its own slot.
  std::vector<int32_t> state_ids;
  state_ids.reserve(sequences);
  for (int32_t seq = 0; seq < sequences; ++seq) {
    state_ids.emplace_back(static_cast<int32_t>(kReservedStateSlots) + seq);
  }
  params.embedding.linear_state_ids = state_ids;
  params.embedding.linear_state_read_ids = state_ids;
  params.embedding.linear_state_indices = torch::tensor(state_ids, ints);
  const bool continuing = !step.prefill;
  params.linear_state_validity_mask.assign(sequences, continuing);
  params.linear_state_validity_mask_tensor =
      torch::full({sequences}, continuing, options.dtype(torch::kBool));

  if (step.accepted > 0) {
    params.meta.num_speculative_tokens = params.meta.q_max_seq_len - 1;
    params.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
    params.num_accepted_tokens_host.assign(sequences, step.accepted);
    params.num_accepted_tokens = torch::full({sequences}, step.accepted, ints);
  }
  return params;
}

// Deterministic token ids that stay inside the vocabulary and plant one EOS so
// the per-layer embedding exercises its lexical-history reset.
torch::Tensor make_tokens(int64_t count,
                          int64_t step,
                          const torch::TensorOptions& options) {
  auto tokens =
      (torch::arange(count, options.dtype(torch::kInt32)) * 37 + step * 11 + 13)
          .remainder(kVocabSize);
  if (count > 2) {
    tokens[count / 2].fill_(kEosTokenId);
  }
  return tokens;
}

torch::Tensor make_positions(const StepPlan& step,
                             const torch::TensorOptions& options) {
  const auto ints = options.dtype(torch::kInt32);
  std::vector<torch::Tensor> parts;
  parts.reserve(step.query_lens.size());
  for (size_t seq = 0; seq < step.query_lens.size(); ++seq) {
    const int32_t begin = step.total_lens[seq] - step.query_lens[seq];
    parts.emplace_back(torch::arange(begin, step.total_lens[seq], ints));
  }
  return torch::cat(parts);
}

// Synthetic target hidden states for the MTP draft head, which consumes an
// input embedding instead of token ids.
torch::Tensor make_draft_embedding(int64_t count,
                                   int64_t step,
                                   const torch::TensorOptions& options) {
  return ((torch::arange(count * kResidualWidth,
                         options.dtype(torch::kFloat32)) +
           step)
              .remainder(19) *
          0.01)
      .reshape({count, kResidualWidth})
      .to(options.dtype());
}

std::vector<double> collect_metrics(const ModelOutput& output, bool with_aux) {
  auto hidden = output.hidden_states.to(torch::kCPU, torch::kFloat32)
                    .flatten()
                    .contiguous();
  const int64_t count = hidden.numel();
  CHECK_GT(count, 1);
  CHECK(hidden.isfinite().all().item<bool>())
      << "hidden_states contains non-finite values";
  std::vector<double> metrics;
  metrics.reserve(kNumSamples + 2);
  metrics.emplace_back(hidden.sum().item<double>());
  const float* data = hidden.data_ptr<float>();
  // Endpoints included, so the last token's row is always sampled.
  for (int64_t index = 0; index < kNumSamples; ++index) {
    metrics.emplace_back(
        static_cast<double>(data[index * (count - 1) / (kNumSamples - 1)]));
  }
  if (with_aux) {
    CHECK(output.aux_hidden_states.defined())
        << "aux_hidden_states must be emitted";
    auto aux = output.aux_hidden_states.to(torch::kCPU, torch::kFloat32);
    CHECK(aux.isfinite().all().item<bool>())
        << "aux_hidden_states contains non-finite values";
    metrics.emplace_back(aux.sum().item<double>());
  }
  return metrics;
}

std::string format_metrics(const std::vector<std::vector<double>>& steps) {
  std::ostringstream out;
  out.precision(9);
  out << "{\n";
  for (const auto& step : steps) {
    out << "    {";
    for (size_t index = 0; index < step.size(); ++index) {
      out << (index == 0 ? "" : ", ") << step[index];
    }
    out << "},\n";
  }
  out << "}";
  return out.str();
}

bool check_metrics(const std::string& label,
                   const std::vector<std::vector<double>>& actual,
                   const std::vector<std::vector<double>>& expected) {
  if (expected.empty()) {
    LOG(ERROR) << "[baseline] " << label
               << " has no expected numbers. Paste these into this test:\n"
               << format_metrics(actual);
    return false;
  }
  if (actual.size() != expected.size()) {
    LOG(ERROR) << "[baseline] " << label << " produced " << actual.size()
               << " steps, expected " << expected.size();
    return false;
  }
  bool matched = true;
  for (size_t step = 0; step < actual.size(); ++step) {
    if (actual[step].size() != expected[step].size()) {
      LOG(ERROR) << "[baseline] " << label << " step " << step << " produced "
                 << actual[step].size() << " values, expected "
                 << expected[step].size();
      matched = false;
      continue;
    }
    for (size_t index = 0; index < actual[step].size(); ++index) {
      const double want = expected[step][index];
      const double got = actual[step][index];
      if (!std::isfinite(got) || !std::isfinite(want)) {
        LOG(ERROR) << "[baseline] " << label << " step " << step << " value "
                   << index << ": nonfinite metric, got " << got
                   << ", expected " << want;
        matched = false;
        continue;
      }
      if (std::abs(got - want) >
          kBaselineTolerance + kBaselineTolerance * std::abs(want)) {
        LOG(ERROR) << "[baseline] " << label << " step " << step << " value "
                   << index << ": got " << got << ", expected " << want;
        matched = false;
      }
    }
  }
  if (!matched) {
    LOG(ERROR) << "[baseline] " << label << " actual numbers:\n"
               << format_metrics(actual);
  }
  return matched;
}

struct ScenarioShape {
  std::vector<StepPlan> steps;
  int64_t table_columns = 0;
  int64_t sequence_pages = 0;
  int64_t pages = 0;
  int64_t state_slots = 0;
  int64_t stride = 1;
  int32_t num_speculative_tokens = 0;
  bool draft = false;
  bool with_aux = false;
};

// Two sequences of very different length: the long one passes indexer_budget,
// so the sparse top-k selection runs, while the short one stays dense.
// Decode steps give every sequence the same query length.
ScenarioShape make_forward_shape() {
  ScenarioShape shape;
  const std::vector<int32_t> prefill{kIndexTopk + 16, 6};
  std::vector<int32_t> totals = prefill;
  shape.steps.emplace_back(StepPlan{prefill, totals, /*prefill=*/true, 0});
  for (int32_t decode = 0; decode < 3; ++decode) {
    for (auto& total : totals) {
      ++total;
    }
    shape.steps.emplace_back(StepPlan{std::vector<int32_t>(totals.size(), 1),
                                      totals,
                                      /*prefill=*/false,
                                      0});
  }
  shape.sequence_pages = pages_per_sequence(totals.front()) + 1;
  shape.table_columns = shape.sequence_pages;
  shape.pages = kReservedPages + shape.sequence_pages * totals.size();
  shape.state_slots = kReservedStateSlots + totals.size();
  return shape;
}

// Four verification steps of three tokens. The third one rewinds two rejected
// tokens, which must restore the per-layer embedding and recurrent state.
ScenarioShape make_spec_verify_shape() {
  ScenarioShape shape;
  shape.stride = 3;
  shape.num_speculative_tokens = 2;
  shape.with_aux = true;
  int32_t previous = 0;
  for (int32_t step = 0; step < 5; ++step) {
    const int32_t span = step == 0 ? 4 : static_cast<int32_t>(shape.stride);
    if (step == 2) {
      previous -= 2;
    }
    const int32_t total = previous + span;
    const int32_t accepted =
        step == 0 ? 0 : (step < 3 ? 1 : static_cast<int32_t>(shape.stride));
    shape.steps.emplace_back(
        StepPlan{{span}, {total}, /*prefill=*/step == 0, accepted});
    previous = total;
  }
  shape.sequence_pages = pages_per_sequence(previous) + 1;
  shape.table_columns = shape.sequence_pages;
  shape.pages = kReservedPages + shape.sequence_pages;
  shape.state_slots = kReservedStateSlots + 1;
  return shape;
}

ScenarioShape make_mtp_draft_shape() {
  ScenarioShape shape;
  shape.draft = true;
  shape.with_aux = true;
  int32_t total = 0;
  for (int32_t step = 0; step < 4; ++step) {
    const int32_t span = step == 0 ? 4 : 1;
    total += span;
    shape.steps.emplace_back(
        StepPlan{{span}, {total}, /*prefill=*/step == 0, 0});
  }
  shape.sequence_pages = pages_per_sequence(total) + 1;
  shape.table_columns = shape.sequence_pages;
  shape.pages = kReservedPages + shape.sequence_pages;
  shape.state_slots = kReservedStateSlots + 1;
  return shape;
}

ScenarioShape make_shape(Scenario scenario) {
  switch (scenario) {
    case Scenario::FORWARD:
      return make_forward_shape();
    case Scenario::SPEC_VERIFY:
      return make_spec_verify_shape();
    case Scenario::MTP_DRAFT:
      return make_mtp_draft_shape();
  }
  LOG(FATAL) << "Unhandled scenario";
}

std::string scenario_name(Scenario scenario) {
  switch (scenario) {
    case Scenario::FORWARD:
      return "forward";
    case Scenario::SPEC_VERIFY:
      return "spec_verify";
    case Scenario::MTP_DRAFT:
      return "mtp_draft";
  }
  LOG(FATAL) << "Unhandled scenario";
}

// Expected numbers per scenario and tensor parallel size. Each row is one step:
// the FP32 sum of hidden_states, kNumSamples evenly spaced samples of it, and
// for the speculative and draft scenarios the sum of aux_hidden_states. An
// empty table fails the test and prints a paste-ready replacement.
const std::vector<std::vector<double>>& baseline(Scenario scenario,
                                                 int32_t tp) {
  static const std::vector<std::vector<double>> kForwardTp1 = {
      {6566.17578,
       -0.20703125,
       0.110351562,
       0.263671875,
       0.229492188,
       -0.205078125,
       0.15234375,
       -0.5,
       0.23046875,
       0.0277099609,
       -0.65625,
       0.50390625,
       -0.0324707031},
      {0.986976624,
       -0.63671875,
       0.34765625,
       -0.462890625,
       0.2890625,
       0.59765625,
       -0.26171875,
       -0.828125,
       0.82421875,
       -0.2890625,
       -0.240234375,
       -0.228515625,
       -0.5625},
      {-18.7776871,
       0.135742188,
       0.205078125,
       -0.00994873047,
       -0.443359375,
       -0.671875,
       0.455078125,
       -0.240234375,
       -0.54296875,
       -0.0179443359,
       -0.208984375,
       0.0541992188,
       0.396484375},
      {-3.88282013,
       0.165039062,
       0.209960938,
       0.439453125,
       -0.8359375,
       -0.5,
       0.640625,
       0.25390625,
       -0.188476562,
       -0.734375,
       0.68359375,
       0.640625,
       0.474609375},
  };
  static const std::vector<std::vector<double>> kForwardTp2 = {
      {6566.07373,
       -0.20703125,
       0.110351562,
       0.263671875,
       0.229492188,
       -0.205078125,
       0.15234375,
       -0.5,
       0.23046875,
       0.0277099609,
       -0.65625,
       0.50390625,
       -0.0324707031},
      {0.982078552,
       -0.63671875,
       0.34765625,
       -0.462890625,
       0.2890625,
       0.59765625,
       -0.26171875,
       -0.828125,
       0.82421875,
       -0.2890625,
       -0.240234375,
       -0.228515625,
       -0.5625},
      {-18.7837219,
       0.135742188,
       0.205078125,
       -0.00994873047,
       -0.443359375,
       -0.671875,
       0.455078125,
       -0.240234375,
       -0.54296875,
       -0.0179443359,
       -0.208984375,
       0.0541992188,
       0.396484375},
      {-3.87183762,
       0.165039062,
       0.209960938,
       0.439453125,
       -0.8359375,
       -0.5,
       0.640625,
       0.25390625,
       -0.188476562,
       -0.734375,
       0.68359375,
       0.640625,
       0.474609375},
  };
  static const std::vector<std::vector<double>> kForwardTp4 = {
      {6565.96191,
       -0.20703125,
       0.110351562,
       0.263671875,
       0.229492188,
       -0.205078125,
       0.15234375,
       -0.5,
       0.23046875,
       0.0277099609,
       -0.65625,
       0.50390625,
       -0.0324707031},
      {0.990386963,
       -0.63671875,
       0.34765625,
       -0.462890625,
       0.2890625,
       0.59765625,
       -0.26171875,
       -0.828125,
       0.82421875,
       -0.2890625,
       -0.240234375,
       -0.228515625,
       -0.5625},
      {-18.7809525,
       0.135742188,
       0.205078125,
       -0.00994873047,
       -0.443359375,
       -0.671875,
       0.455078125,
       -0.240234375,
       -0.54296875,
       -0.0179443359,
       -0.208984375,
       0.0541992188,
       0.396484375},
      {-3.86835861,
       0.165039062,
       0.209960938,
       0.439453125,
       -0.8359375,
       -0.5,
       0.640625,
       0.25390625,
       -0.188476562,
       -0.734375,
       0.68359375,
       0.640625,
       0.474609375},
  };
  static const std::vector<std::vector<double>> kForwardTp8 = {
      {6566.19971,
       -0.20703125,
       0.110351562,
       0.263671875,
       0.229492188,
       -0.205078125,
       0.15234375,
       -0.5,
       0.23046875,
       0.0277099609,
       -0.65625,
       0.50390625,
       -0.0324707031},
      {0.977546692,
       -0.63671875,
       0.34765625,
       -0.462890625,
       0.2890625,
       0.59765625,
       -0.26171875,
       -0.828125,
       0.82421875,
       -0.2890625,
       -0.240234375,
       -0.228515625,
       -0.5625},
      {-18.7799988,
       0.135742188,
       0.205078125,
       -0.00994873047,
       -0.443359375,
       -0.671875,
       0.455078125,
       -0.240234375,
       -0.54296875,
       -0.0179443359,
       -0.208984375,
       0.0541992188,
       0.396484375},
      {-3.88252258,
       0.165039062,
       0.209960938,
       0.439453125,
       -0.8359375,
       -0.5,
       0.640625,
       0.255859375,
       -0.188476562,
       -0.734375,
       0.68359375,
       0.640625,
       0.474609375},
  };
  static const std::vector<std::vector<double>> kSpecVerifyTp1 = {
      {-19.163147,
       -0.20703125,
       -0.703125,
       0.77734375,
       -0.453125,
       -0.16015625,
       0.133789062,
       -0.0766601562,
       0.82421875,
       0.126953125,
       0.185546875,
       -0.5,
       0.4765625,
       -132.895157},
      {16.457407,
       -0.73828125,
       -0.05078125,
       0.330078125,
       -0.41015625,
       -0.57421875,
       -0.0192871094,
       0.1484375,
       0.211914062,
       0.423828125,
       -0.162109375,
       0.3359375,
       0.318359375,
       113.442688},
      {14.5561676,
       0.12109375,
       0.7421875,
       -0.396484375,
       0.7421875,
       -0.48046875,
       0.180664062,
       0.176757812,
       0.30078125,
       -0.0255126953,
       0.353515625,
       -0.67578125,
       0.408203125,
       98.4775925},
      {-11.7593231,
       0.110839844,
       -0.189453125,
       -0.8046875,
       0.89453125,
       -0.54296875,
       0.157226562,
       0.22265625,
       0.168945312,
       -0.8046875,
       0.828125,
       -0.625,
       0.56640625,
       -80.513504},
      {33.8877182,
       0.60546875,
       -0.22265625,
       0.29296875,
       -0.28125,
       -0.5234375,
       0.0434570312,
       0.110839844,
       0.239257812,
       -0.57421875,
       0.345703125,
       -0.8828125,
       -0.259765625,
       222.064087},
  };
  static const std::vector<std::vector<double>> kSpecVerifyTp2 = {
      {-19.1488495,
       -0.20703125,
       -0.703125,
       0.77734375,
       -0.453125,
       -0.16015625,
       0.133789062,
       -0.0766601562,
       0.82421875,
       0.126953125,
       0.185546875,
       -0.5,
       0.4765625,
       -132.857208},
      {16.4590797,
       -0.73828125,
       -0.05078125,
       0.330078125,
       -0.41015625,
       -0.57421875,
       -0.0192871094,
       0.1484375,
       0.211914062,
       0.423828125,
       -0.162109375,
       0.3359375,
       0.318359375,
       113.443436},
      {14.5420074,
       0.12109375,
       0.7421875,
       -0.396484375,
       0.7421875,
       -0.48046875,
       0.180664062,
       0.176757812,
       0.30078125,
       -0.0255126953,
       0.353515625,
       -0.67578125,
       0.408203125,
       98.4237061},
      {-11.7562866,
       0.110839844,
       -0.189453125,
       -0.8046875,
       0.89453125,
       -0.54296875,
       0.157226562,
       0.22265625,
       0.168945312,
       -0.8046875,
       0.828125,
       -0.625,
       0.56640625,
       -80.4978638},
      {33.8773575,
       0.60546875,
       -0.22265625,
       0.29296875,
       -0.28125,
       -0.5234375,
       0.0434570312,
       0.110839844,
       0.239257812,
       -0.57421875,
       0.345703125,
       -0.8828125,
       -0.259765625,
       222.096024},
  };
  static const std::vector<std::vector<double>> kSpecVerifyTp4 = {
      {-19.1717606,
       -0.20703125,
       -0.703125,
       0.77734375,
       -0.453125,
       -0.16015625,
       0.133789062,
       -0.0766601562,
       0.82421875,
       0.126953125,
       0.185546875,
       -0.5,
       0.4765625,
       -132.832306},
      {16.4494591,
       -0.73828125,
       -0.05078125,
       0.330078125,
       -0.41015625,
       -0.57421875,
       -0.0192871094,
       0.1484375,
       0.211914062,
       0.423828125,
       -0.162109375,
       0.3359375,
       0.318359375,
       113.400192},
      {14.5442505,
       0.12109375,
       0.7421875,
       -0.396484375,
       0.7421875,
       -0.48046875,
       0.180664062,
       0.176757812,
       0.30078125,
       -0.0255126953,
       0.353515625,
       -0.67578125,
       0.408203125,
       98.4408646},
      {-11.7842712,
       0.110839844,
       -0.189453125,
       -0.8046875,
       0.89453125,
       -0.54296875,
       0.157226562,
       0.22265625,
       0.168945312,
       -0.8046875,
       0.828125,
       -0.625,
       0.56640625,
       -80.5391541},
      {33.8899689,
       0.60546875,
       -0.22265625,
       0.29296875,
       -0.28125,
       -0.5234375,
       0.0434570312,
       0.110839844,
       0.239257812,
       -0.57421875,
       0.34375,
       -0.8828125,
       -0.259765625,
       222.065811},
  };
  static const std::vector<std::vector<double>> kSpecVerifyTp8 = {
      {-19.18396,
       -0.20703125,
       -0.703125,
       0.77734375,
       -0.453125,
       -0.16015625,
       0.133789062,
       -0.0766601562,
       0.82421875,
       0.126953125,
       0.185546875,
       -0.5,
       0.4765625,
       -132.898926},
      {16.4561234,
       -0.73828125,
       -0.05078125,
       0.330078125,
       -0.41015625,
       -0.57421875,
       -0.0192871094,
       0.1484375,
       0.211914062,
       0.423828125,
       -0.162109375,
       0.3359375,
       0.318359375,
       113.419167},
      {14.5400162,
       0.12109375,
       0.7421875,
       -0.396484375,
       0.7421875,
       -0.48046875,
       0.180664062,
       0.176757812,
       0.30078125,
       -0.0255126953,
       0.353515625,
       -0.67578125,
       0.408203125,
       98.4486847},
      {-11.7491913,
       0.110839844,
       -0.189453125,
       -0.8046875,
       0.89453125,
       -0.54296875,
       0.157226562,
       0.22265625,
       0.168945312,
       -0.8046875,
       0.828125,
       -0.625,
       0.56640625,
       -80.4782562},
      {33.8716202,
       0.60546875,
       -0.22265625,
       0.29296875,
       -0.28125,
       -0.5234375,
       0.0434570312,
       0.110839844,
       0.239257812,
       -0.57421875,
       0.345703125,
       -0.8828125,
       -0.259765625,
       222.081818},
  };
  static const std::vector<std::vector<double>> kMtpDraftTp1 = {
      {-46.1892548,
       -0.1484375,
       -0.44140625,
       0.484375,
       -0.5546875,
       0.231445312,
       -0.4296875,
       -0.82421875,
       -0.146484375,
       0.78515625,
       -0.380859375,
       -0.5703125,
       -0.110839844,
       -134.43399},
      {-4.18684387,
       0.6015625,
       0.466796875,
       -0.58203125,
       -0.0456542969,
       -1,
       0.45703125,
       0.223632812,
       0.62890625,
       -0.188476562,
       0.248046875,
       0.215820312,
       -0.57421875,
       -10.8193016},
      {-8.17118835,
       -0.37109375,
       0.0388183594,
       -0.134765625,
       -0.447265625,
       -0.151367188,
       -0.107910156,
       0.84765625,
       0.4921875,
       -0.178710938,
       0.0844726562,
       0.45703125,
       -0.30859375,
       -21.0960293},
      {2.83841705,
       0.0041809082,
       -0.361328125,
       -0.93359375,
       -0.2734375,
       -0.419921875,
       0.447265625,
       0.0622558594,
       0.671875,
       -0.44921875,
       -0.099609375,
       1.0859375,
       -0.103515625,
       9.25053787},
  };
  static const std::vector<std::vector<double>> kMtpDraftTp2 = {
      {-46.1782951,
       -0.1484375,
       -0.44140625,
       0.484375,
       -0.5546875,
       0.231445312,
       -0.4296875,
       -0.82421875,
       -0.146484375,
       0.78515625,
       -0.380859375,
       -0.5703125,
       -0.110839844,
       -134.443268},
      {-4.19320679,
       0.6015625,
       0.466796875,
       -0.58203125,
       -0.0458984375,
       -1,
       0.45703125,
       0.223632812,
       0.62890625,
       -0.188476562,
       0.248046875,
       0.215820312,
       -0.57421875,
       -10.8218994},
      {-8.17281342,
       -0.37109375,
       0.0388183594,
       -0.134765625,
       -0.4453125,
       -0.151367188,
       -0.107910156,
       0.84765625,
       0.4921875,
       -0.178710938,
       0.0844726562,
       0.45703125,
       -0.30859375,
       -21.0959015},
      {2.83457184,
       0.00411987305,
       -0.361328125,
       -0.93359375,
       -0.2734375,
       -0.419921875,
       0.447265625,
       0.0622558594,
       0.671875,
       -0.44921875,
       -0.099609375,
       1.0859375,
       -0.103515625,
       9.24173737},
  };
  static const std::vector<std::vector<double>> kMtpDraftTp4 = {
      {-46.2074814,
       -0.1484375,
       -0.44140625,
       0.484375,
       -0.5546875,
       0.231445312,
       -0.4296875,
       -0.82421875,
       -0.146484375,
       0.78515625,
       -0.380859375,
       -0.5703125,
       -0.110839844,
       -134.499649},
      {-4.20295715,
       0.6015625,
       0.466796875,
       -0.58203125,
       -0.0458984375,
       -1,
       0.45703125,
       0.223632812,
       0.62890625,
       -0.189453125,
       0.248046875,
       0.21484375,
       -0.57421875,
       -10.8286476},
      {-8.18273926,
       -0.37109375,
       0.0388183594,
       -0.134765625,
       -0.447265625,
       -0.151367188,
       -0.107910156,
       0.84765625,
       0.4921875,
       -0.178710938,
       0.0844726562,
       0.45703125,
       -0.30859375,
       -21.1210556},
      {2.82813263,
       0.0041809082,
       -0.361328125,
       -0.93359375,
       -0.2734375,
       -0.419921875,
       0.4453125,
       0.0622558594,
       0.671875,
       -0.44921875,
       -0.099609375,
       1.0859375,
       -0.103027344,
       9.24049187},
  };
  static const std::vector<std::vector<double>> kMtpDraftTp8 = {
      {-46.1735306,
       -0.149414062,
       -0.44140625,
       0.484375,
       -0.5546875,
       0.231445312,
       -0.4296875,
       -0.82421875,
       -0.146484375,
       0.78515625,
       -0.380859375,
       -0.5703125,
       -0.110839844,
       -134.455643},
      {-4.19390869,
       0.6015625,
       0.466796875,
       -0.58203125,
       -0.0454101562,
       -1,
       0.45703125,
       0.223632812,
       0.62890625,
       -0.188476562,
       0.248046875,
       0.215820312,
       -0.57421875,
       -10.8336639},
      {-8.17932129,
       -0.37109375,
       0.0388183594,
       -0.134765625,
       -0.4453125,
       -0.151367188,
       -0.107910156,
       0.84765625,
       0.4921875,
       -0.178710938,
       0.0844726562,
       0.45703125,
       -0.30859375,
       -21.1213188},
      {2.84481812,
       0.00408935547,
       -0.361328125,
       -0.93359375,
       -0.2734375,
       -0.419921875,
       0.447265625,
       0.0625,
       0.671875,
       -0.44921875,
       -0.099609375,
       1.0859375,
       -0.103515625,
       9.2612114},
  };
  static const std::vector<std::vector<double>> kEmpty = {};
  switch (scenario) {
    case Scenario::FORWARD:
      switch (tp) {
        case 1:
          return kForwardTp1;
        case 2:
          return kForwardTp2;
        case 4:
          return kForwardTp4;
        case 8:
          return kForwardTp8;
        default:
          return kEmpty;
      }
    case Scenario::SPEC_VERIFY:
      switch (tp) {
        case 1:
          return kSpecVerifyTp1;
        case 2:
          return kSpecVerifyTp2;
        case 4:
          return kSpecVerifyTp4;
        case 8:
          return kSpecVerifyTp8;
        default:
          return kEmpty;
      }
    case Scenario::MTP_DRAFT:
      switch (tp) {
        case 1:
          return kMtpDraftTp1;
        case 2:
          return kMtpDraftTp2;
        case 4:
          return kMtpDraftTp4;
        case 8:
          return kMtpDraftTp8;
        default:
          return kEmpty;
      }
  }
  return kEmpty;
}

// The eager fallback must ignore the padding rows used by draft replay.
void check_qsa_padding_slot(const ModelContext& context) {
  const auto& options = context.get_tensor_options();
  auto caches = make_caches(context.get_model_args(), 1, 3, 2, 1, options);
  auto& cache = caches.back();
  WeightBuilder weights;
  add_qsa(weights, "");
  layer::Qwen4ExpQSA qsa(context);
  qsa->load_state_dict(StateDict(weights.release()));
  auto params = make_params(StepPlan{{2}, {2}, true}, 1, 1, options);
  params.attention.device.new_cache_slots[1].fill_(-1);
  // A strided RoPE table exercises the unfused projection.
  const auto cos =
      torch::ones({2, 2 * kRotaryDim}, options).slice(1, 0, 2 * kRotaryDim, 2);
  auto buffers = {
      cache.get_k_cache(), cache.get_v_cache(), cache.get_index_cache()};
  for (const auto& buffer : buffers) {
    buffer.fill_(3);
  }
  qsa->forward(torch::ones({2, kHiddenSize}, options),
               cos,
               torch::zeros_like(cos),
               cache,
               params);
  for (const auto& buffer : buffers) {
    EXPECT_FALSE(
        buffer.select(0, kReservedPages).select(1, 0).eq(3).all().item<bool>());
    EXPECT_TRUE(buffer.select(0, -1).select(1, -1).eq(3).all().item<bool>());
  }
}

bool run_scenario(Scenario scenario,
                  int32_t tp,
                  const ParallelArgs& parallel,
                  const torch::Device& device,
                  bool history_boundary,
                  bool pd_state,
                  bool expanded_replay) {
  ScenarioShape shape = make_shape(scenario);
  if (expanded_replay) {
    CHECK(scenario == Scenario::MTP_DRAFT);
    shape.stride = 3;
  }
  if (history_boundary) {
    const int32_t stride = static_cast<int32_t>(shape.stride);
    // Alternate a full and a padded batch in one graph bucket. Speculative
    // request buckets are exact through eight, then nine pads to ten.
    const int32_t full_batch = scenario == Scenario::FORWARD ? 4 : 10;
    const int32_t partial_batch = full_batch - 1;
    std::vector<int32_t> totals(full_batch, 10);
    totals[0] = static_cast<int32_t>(kIndexTopk) - stride - 1;
    totals[1] = static_cast<int32_t>(kIndexTopk) - stride - 2;
    totals[2] = 8;
    shape.steps.clear();
    shape.steps.emplace_back(
        StepPlan{totals, totals, /*prefill=*/true, /*accepted=*/0});
    const int32_t first = tp == 1 ? full_batch : partial_batch;
    const int32_t second = tp == 1 ? partial_batch : full_batch;
    const std::array<int32_t, 8> batches{first,
                                         second,
                                         first,
                                         second,
                                         full_batch,
                                         partial_batch,
                                         full_batch,
                                         partial_batch};
    std::vector<bool> verified(full_batch, false);
    for (int32_t batch : batches) {
      const int32_t accepted = scenario == Scenario::SPEC_VERIFY ? 1 : 0;
      for (int32_t seq = 0; seq < batch; ++seq) {
        totals[seq] += stride;
        if (accepted > 0 && verified[seq]) {
          totals[seq] -= stride - accepted;
        }
        verified[seq] = true;
      }
      shape.steps.emplace_back(
          StepPlan{std::vector<int32_t>(batch, stride),
                   std::vector<int32_t>(totals.begin(), totals.begin() + batch),
                   false,
                   accepted});
    }
    shape.sequence_pages = pages_per_sequence(totals.front()) + 1;
    shape.table_columns = shape.sequence_pages;
    shape.pages = kReservedPages + full_batch * shape.sequence_pages;
    shape.state_slots = kReservedStateSlots + full_batch;
  }
  ModelArgs args = make_model_args();
  if (shape.draft) {
    configure_qwen4_mtp_args(args, /*is_python_model=*/false);
  }
  SpeculativeConfig::get_instance().num_speculative_tokens(
      shape.num_speculative_tokens);

  auto options = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  ModelContext context(parallel, args, QuantArgs(), options);
  if (expanded_replay && tp == 1) {
    check_qsa_padding_slot(context);
    if (::testing::Test::HasFailure()) {
      return false;
    }
  }
  Qwen4ExpForCausalLM holder(context);
  holder->load_model(
      std::make_unique<RandomWeightLoader>(args, make_weights(device, args)));
  CountingQwen4 model(holder, options);

  runtime::Options runtime;
  runtime.block_size(static_cast<int32_t>(kBlockSize))
      .max_seqs_per_batch(
          std::max<int32_t>(8, shape.steps.front().query_lens.size()))
      .num_speculative_tokens(shape.num_speculative_tokens)
      .enable_speculative_decode(shape.num_speculative_tokens > 0)
      .is_draft_engine(shape.draft)
      .enable_graph_aux_hidden_states(shape.with_aux);
  mlu::MluGraphExecutorImpl executor(&model, args, device, runtime);

  bool matched = true;
  std::vector<torch::Tensor> reference_hidden;
  std::vector<torch::Tensor> reference_aux;
  reference_hidden.reserve(shape.steps.size());
  reference_aux.reserve(shape.steps.size());
  const int32_t paths = expanded_replay ? 3 : 2;
  for (int32_t path = 0; path < paths; ++path) {
    const bool graph = path == paths - 1;
    auto caches = make_caches(
        args, tp, shape.pages, shape.state_slots, shape.stride, options);
    if (graph) {
      model.initialize_request_state(caches);
    }
    std::vector<std::vector<double>> metrics;
    metrics.reserve(shape.steps.size());
    for (size_t step = 0; step < shape.steps.size(); ++step) {
      const StepPlan& plan = shape.steps[step];
      auto params =
          make_params(plan, shape.table_columns, shape.sequence_pages, options);
      if (expanded_replay && path > 0 && !plan.prefill) {
        // Mirror the runtime draft replay builder: one attention row per token,
        // repeated page tables, and separate original-request state metadata.
        params.attention.host.kpool_query_lens = plan.query_lens;
        std::vector<int32_t> query_offsets{0};
        std::vector<int32_t> total_offsets{0};
        std::vector<int64_t> table_rows;
        for (size_t seq = 0; seq < plan.query_lens.size(); ++seq) {
          const int32_t context = plan.total_lens[seq] - plan.query_lens[seq];
          for (int32_t row = 0; row < plan.query_lens[seq]; ++row) {
            query_offsets.emplace_back(query_offsets.back() + 1);
            total_offsets.emplace_back(total_offsets.back() + context + row +
                                       1);
            table_rows.emplace_back(seq);
          }
        }
        const auto ints = options.dtype(torch::kInt32);
        params.meta.num_sequences = table_rows.size();
        params.meta.q_max_seq_len = 1;
        params.attention.host.q_seq_lens = query_offsets;
        params.attention.host.kv_seq_lens = total_offsets;
        params.attention.device.q_seq_lens = torch::tensor(query_offsets, ints);
        params.attention.device.q_cu_seq_lens =
            params.attention.device.q_seq_lens;
        params.attention.device.kv_seq_lens =
            torch::tensor(total_offsets, ints);
        params.attention.device.block_tables =
            params.attention.device.block_tables.index_select(
                0, torch::tensor(table_rows, options.dtype(torch::kInt64)));
      }
      const int64_t count = params.attention.device.new_cache_slots.numel();
      auto positions = make_positions(plan, options);
      auto tokens = make_tokens(count, static_cast<int64_t>(step), options);
      if (shape.draft) {
        // The production draft has only QSA and no recurrent slots.
        params.clear_linear_attention_state();
        params.embedding.input_embedding =
            make_draft_embedding(count, static_cast<int64_t>(step), options);
      }
      const int64_t calls = model.calls_;
      const ModelOutput output =
          graph ? executor.run(tokens, positions, caches, params)
                : model.forward(tokens, positions, caches, params);
      Device(device).synchronize_default_stream();
      metrics.emplace_back(collect_metrics(output, shape.with_aux));
      if (history_boundary) {
        auto hidden = output.hidden_states.to(torch::kCPU, torch::kFloat32);
        if (path == 0) {
          reference_hidden.emplace_back(hidden.clone());
          if (shape.with_aux) {
            reference_aux.emplace_back(
                output.aux_hidden_states.to(torch::kCPU, torch::kFloat32)
                    .clone());
          }
        } else {
          const bool hidden_matches = torch::allclose(
              hidden, reference_hidden[step], kTolerance, kTolerance);
          EXPECT_TRUE(hidden_matches)
              << "padding step " << step << " max error="
              << (hidden - reference_hidden[step]).abs().max().item<float>();
          matched = hidden_matches && matched;
          if (shape.with_aux) {
            const bool aux_matches = torch::allclose(
                output.aux_hidden_states.to(torch::kCPU, torch::kFloat32),
                reference_aux[step],
                kTolerance,
                kTolerance);
            EXPECT_TRUE(aux_matches) << "padding auxiliary step " << step;
            matched = aux_matches && matched;
          }
        }
      }
      if (graph && step > 1 && !plan.prefill) {
        EXPECT_EQ(model.calls_, calls)
            << scenario_name(scenario) << " step " << step
            << ": piecewise replay must not recapture at a history boundary";
        matched = matched && model.calls_ == calls;
      }
    }
    const std::string label = scenario_name(scenario) + "_tp" +
                              std::to_string(tp) +
                              (graph ? "_graph" : "_eager");
    if (!history_boundary) {
      matched =
          check_metrics(label, metrics, baseline(scenario, tp)) && matched;
    }
  }
  return matched;
}

int32_t run_rank(Scenario scenario,
                 int32_t rank,
                 int32_t tp,
                 int32_t port,
                 bool history_boundary,
                 bool pd_state,
                 bool expanded_replay) {
  // Bounds a stuck collective, including a peer that died during setup.
  ::alarm(kChildTimeoutSeconds);
  if (Platform::device_count() < tp) {
    return kExitSkip;
  }
  Device device(rank);
  device.set_device();
  triton_jit::JITKernel::initialize_backend();

  KVCacheConfig::get_instance().block_size(static_cast<int32_t>(kBlockSize));
  KVCacheConfig::get_instance().enable_prefix_cache(false);
  KVCacheConfig::get_instance().enable_in_batch_prefix_cache(false);
  SchedulerConfig::get_instance().max_seqs_per_batch(8);
  ExecutionConfig::get_instance().enable_graph(false);

  ProcessGroup single_rank(/*rank=*/0, /*world_size=*/1, device.unwrap());
  std::unique_ptr<ProcessGroup> tp_group;
  if (tp > 1) {
    tp_group = create_process_group(rank,
                                    tp,
                                    tp,
                                    port,
                                    /*trans=*/false,
                                    "127.0.0.1",
                                    "qwen4_exp_tp_group",
                                    device.unwrap());
    // TCPStore construction does not wait for every peer; one collective keeps
    // the server alive until all ranks have joined.
    torch::Tensor rendezvous = torch::ones(
        {1},
        torch::TensorOptions().dtype(torch::kFloat32).device(device.unwrap()));
    tp_group->allreduce(rendezvous);
    CHECK_EQ(rendezvous.item<float>(), static_cast<float>(tp))
        << "Tensor parallel group did not reach every rank";
  }
  ProcessGroup* group = tp > 1 ? tp_group.get() : &single_rank;
  ParallelArgs parallel(rank, tp, /*dp_size=*/1, group);
  parallel.tp_group_ = group;
  parallel.single_rank_group_ = &single_rank;
  parallel.moe_tp_group_ = group;

  torch::NoGradGuard guard;
  return run_scenario(scenario,
                      tp,
                      parallel,
                      device.unwrap(),
                      history_boundary,
                      pd_state,
                      expanded_replay)
             ? 0
             : kExitMismatch;
}

void wait_for_ranks(const std::vector<pid_t>& children) {
  int32_t skipped = 0;
  int32_t failed = 0;
  for (size_t rank = 0; rank < children.size(); ++rank) {
    int32_t status = 0;
    pid_t waited = -1;
    do {
      waited = ::waitpid(children[rank], &status, /*options=*/0);
    } while (waited < 0 && errno == EINTR);
    ASSERT_EQ(waited, children[rank]);
    const int32_t exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    skipped += exit_code == kExitSkip ? 1 : 0;
    if (!WIFEXITED(status)) {
      ADD_FAILURE() << "Rank " << rank << " terminated by signal "
                    << (WIFSIGNALED(status) ? WTERMSIG(status) : 0);
      ++failed;
    } else if (exit_code != 0 && exit_code != kExitSkip) {
      ADD_FAILURE() << "Rank " << rank << " exited with code " << exit_code
                    << "; see its [baseline] log lines.";
      ++failed;
    }
  }
  if (static_cast<size_t>(skipped) == children.size()) {
    GTEST_SKIP() << "Requires " << children.size() << " MLU devices.";
  }
  ASSERT_EQ(skipped, 0);
  ASSERT_EQ(failed, 0);
}

void run_scenario_forked(Scenario scenario,
                         int32_t tp,
                         bool history_boundary,
                         bool pd_state,
                         bool expanded_replay) {
  // Never query the device count here: that initializes the MLU driver in this
  // process and every forked child then aborts. Each rank checks for itself and
  // reports kExitSkip instead.
  const int32_t port = tp > 1 ? net::get_local_free_port() : 0;
  ASSERT_TRUE(tp == 1 || port > 0);

  // Fork before any MLU initialization in this process.
  std::vector<pid_t> children;
  children.reserve(tp);
  for (int32_t rank = 0; rank < tp; ++rank) {
    const pid_t child = ::fork();
    ASSERT_GE(child, 0) << "fork failed: " << std::strerror(errno);
    if (child == 0) {
      exit_child([&] {
        return run_rank(scenario,
                        rank,
                        tp,
                        port,
                        history_boundary,
                        pd_state,
                        expanded_replay);
      });
    }
    children.emplace_back(child);
  }

  wait_for_ranks(children);
}

// Compare complete tensors and caches against the same TP/EP layout without
// PCP, then continue decoding from both states. Each child owns both models.
// Frozen baselines compare the same layout across revisions. The original
// cross-layout tests remain independent and are also required during recording.
constexpr double kCpRegressionTolerance = 1e-3;
// CP changes BF16 GEMM shapes and reduction order. Validated by the complete
// 29-case suite and a 57/64 thinking E2E run (2026-10-21). The maximum
// abs(actual - expected) / (1 + abs(expected)) is given 10% headroom.
// This tolerance does not apply to same-layout frozen baselines or graph tests.
constexpr double kCpCrossLayoutTolerance = 0.012488174077578053;

void check_gdn_pcp_padding(const ModelContext& context,
                           KVCache& cache,
                           KVCache& reference) {
  const auto& options = context.get_tensor_options();
  layer::Qwen3_5GatedDeltaNet gdn(context.get_model_args(),
                                  context.get_quant_args(),
                                  context.get_parallel_args(),
                                  options);
  WeightBuilder weights;
  add_gated_delta_net(weights, "");
  gdn->load_state_dict(StateDict(weights.release()));
  const StepPlan step{{128, 1}, {128, 1}, true};
  auto* group = context.get_parallel_args().cp_group_;
  auto cp_plan = layer::prefill_cp::build_context(step.query_lens,
                                                  group->rank(),
                                                  group,
                                                  /*chunk_size=*/64,
                                                  options.device());
  const int64_t pages = pages_per_sequence(128);
  auto params = make_params(step, pages, pages, options);
  params.embedding.linear_state_ids = {1, 0};
  params.embedding.linear_state_read_ids = params.embedding.linear_state_ids;
  params.embedding.linear_state_indices[1].zero_();
  auto metadata = layer::AttentionMetadataBuilder::build(
      params, false, {}, options.device());
  layer::AttentionMetadataBuilder::build_linear_prefill(metadata, 64);
  auto hidden =
      torch::ones({cp_plan.geometry.total_tokens, kHiddenSize}, options);
  // Rank-specific canaries expose writes even when the gathered padding
  // heads still contain exactly the values each rank initially read.
  const int32_t canary = group->rank() + 1;
  cache.get_conv_cache()[0].fill_(canary);
  cache.get_ssm_cache()[0].fill_(canary);
  cache.get_conv_cache()[1].zero_();
  cache.get_ssm_cache()[1].zero_();
  reference.get_conv_cache()[1].zero_();
  reference.get_ssm_cache()[1].zero_();
  gdn->forward(hidden, metadata, reference, params);
  metadata.gdn_logical_slots.emplace();
  gdn->forward_pcp(layer::prefill_cp::shard_rows(hidden, cp_plan),
                   metadata,
                   cache,
                   params,
                   cp_plan);
  for (const auto& [actual, expected] :
       {std::pair{cache.get_conv_cache(), reference.get_conv_cache()},
        std::pair{cache.get_ssm_cache(), reference.get_ssm_cache()}}) {
    EXPECT_TRUE(actual[0].eq(canary).all().item<bool>());
    EXPECT_GT(expected[1].count_nonzero().item<int64_t>(), 0);
    EXPECT_TRUE(torch::allclose(actual[1],
                                expected[1],
                                kCpCrossLayoutTolerance,
                                kCpCrossLayoutTolerance));
  }
}

int32_t run_cp_rank(int32_t rank,
                    int32_t tp,
                    int32_t cp,
                    bool ep,
                    const std::vector<int32_t>& ports,
                    bool speculative,
                    const std::string& baseline_directory,
                    bool record_baseline,
                    bool pd_state) {
  ::alarm(kChildTimeoutSeconds);
  if (Platform::device_count() < tp * cp) {
    return kExitSkip;
  }
  Device device(rank);
  device.set_device();
  triton_jit::JITKernel::initialize_backend();
  torch::NoGradGuard guard;
  KVCacheConfig::get_instance().block_size(kBlockSize);
  KVCacheConfig::get_instance().enable_prefix_cache(false);
  KVCacheConfig::get_instance().enable_in_batch_prefix_cache(false);
  SpeculativeConfig::get_instance().num_speculative_tokens(speculative ? 3 : 0);
  const int32_t tp_rank = rank % tp;
  const int32_t cp_rank = rank / tp;
  ProcessGroup single(0, 1, device.unwrap());
  auto tp_group = create_process_group(tp_rank,
                                       tp,
                                       tp,
                                       ports[cp_rank],
                                       false,
                                       "127.0.0.1",
                                       "qwen_cp_test_tp",
                                       device.unwrap());
  auto cp_group = create_process_group(cp_rank,
                                       cp,
                                       cp,
                                       ports[cp + tp_rank],
                                       false,
                                       "127.0.0.1",
                                       "qwen_cp_test_cp",
                                       device.unwrap());
  std::unique_ptr<ProcessGroup> ep_group;
  if (ep) {
    ep_group = create_process_group(rank,
                                    tp * cp,
                                    tp * cp,
                                    ports[cp + tp],
                                    false,
                                    "127.0.0.1",
                                    "qwen_cp_test_ep",
                                    device.unwrap());
  }
  ParallelArgs parallel(rank,
                        tp * cp,
                        /*dp_size=*/1,
                        cp,
                        tp_group.get(),
                        /*ep_size=*/ep ? tp * cp : 1);
  parallel.tp_group_ = tp_group.get();
  parallel.tp_size(tp);
  parallel.cp_group_ = cp_group.get();
  parallel.kv_split_size(1);
  parallel.single_rank_group_ = &single;
  parallel.moe_tp_group_ = ep ? &single : tp_group.get();
  parallel.moe_ep_group_ = ep ? ep_group.get() : &single;
  auto reference_parallel = parallel;
  reference_parallel.cp_size(1);
  // Preserve expert ownership and actual TP group; only the PCP planner
  // differs.
  auto transpose_plan = layer::prefill_cp::build_context(
      {257, 3}, cp_rank, cp_group.get(), /*chunk_size=*/64, device.unwrap());
  auto global_rows =
      torch::arange(
          260 * cp * 2 * 3,
          torch::TensorOptions().device(device.unwrap()).dtype(torch::kFloat32))
          .reshape({260, cp * 2, 3});
  auto local_rows = layer::prefill_cp::shard_rows(global_rows, transpose_plan);
  auto head_rows =
      layer::prefill_cp::sequence_to_heads(local_rows, transpose_plan);
  CHECK(torch::equal(head_rows, global_rows.narrow(1, cp_rank * 2, 2)));
  CHECK(torch::equal(
      layer::prefill_cp::heads_to_sequence(head_rows, transpose_plan),
      local_rows));
  auto args = make_model_args();
  auto options =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device.unwrap());
  ModelContext cp_context(parallel, args, QuantArgs(), options);
  ModelContext reference_context(
      reference_parallel, args, QuantArgs(), options);
  Qwen4ExpForCausalLM cp_holder(cp_context);
  Qwen4ExpForCausalLM reference_holder(reference_context);
  cp_holder->load_model(std::make_unique<RandomWeightLoader>(
      args, make_weights(device.unwrap(), args)));
  reference_holder->load_model(std::make_unique<RandomWeightLoader>(
      args, make_weights(device.unwrap(), args)));
  CountingQwen4 model(cp_holder, options);
  CountingQwen4 reference(reference_holder, options);
  constexpr int64_t kPagesPerSequence = 160;
  const int64_t stride = speculative ? 4 : 1;
  auto caches =
      make_caches(args, tp, 1 + 2 * kPagesPerSequence, 3, stride, options);
  auto reference_caches =
      make_caches(args, tp, 1 + 2 * kPagesPerSequence, 3, stride, options);
  model.initialize_request_state(caches);
  std::vector<StepPlan> steps = {
      {{2177, 3}, {2177, 3}, true, 0},
      {{257, 5}, {2434, 8}, false, 0},
      {{3, 3}, {2437, 11}, false, 0},
      {{1, 1}, {2438, 12}, false, 0},
      {{1, 1}, {2439, 13}, false, 0},
  };
  if (speculative) {
    steps[3] = {{4, 4}, {2441, 15}, false, 1};
    steps[4] = {{4, 4}, {2443, 17}, false, 2};
  }
  CpTensorBaseline baseline(baseline_directory, record_baseline, rank);
  const bool compare_reference = baseline_directory.empty() || record_baseline;
  bool matched = true;
  auto compare = [&](const torch::Tensor& actual,
                     const torch::Tensor& expected,
                     const std::string& label) {
    matched = baseline.check(actual, label) && matched;
    if (!compare_reference) {
      return;
    }
    const bool close = torch::allclose(actual.to(torch::kFloat32),
                                       expected.to(torch::kFloat32),
                                       kCpCrossLayoutTolerance,
                                       kCpCrossLayoutTolerance);
    if (!close) {
      auto actual_flat = actual.to(torch::kFloat32).flatten();
      auto expected_flat = expected.to(torch::kFloat32).flatten();
      auto difference = (actual_flat - expected_flat).abs();
      auto allowed = kCpCrossLayoutTolerance * (1 + expected_flat.abs());
      auto ratios = difference / allowed;
      const int64_t worst = ratios.argmax().item<int64_t>();
      LOG(ERROR) << "CP rank=" << rank << " " << label
                 << " max_error=" << difference.max().item<float>()
                 << " max_ratio=" << ratios[worst].item<float>()
                 << " actual=" << actual_flat[worst].item<float>()
                 << " expected=" << expected_flat[worst].item<float>()
                 << " allowed=" << allowed[worst].item<float>()
                 << " mismatches=" << (ratios > 1).sum().item<int64_t>()
                 << " elements=" << actual_flat.numel();
    }
    matched = close && matched;
  };
  for (size_t step = 0; step < steps.size(); ++step) {
    auto params =
        make_params(steps[step], kPagesPerSequence, kPagesPerSequence, options);
    if (step == 1 || step == 2) {
      params.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
    }
    auto tokens = make_tokens(
        params.attention.device.new_cache_slots.numel(), step, options);
    auto positions = make_positions(steps[step], options);
    ModelOutput expected;
    if (compare_reference) {
      expected = reference.forward(tokens, positions, reference_caches, params);
    }
    auto actual = model.forward(tokens, positions, caches, params);
    compare(actual.hidden_states,
            expected.hidden_states,
            "hidden step=" + std::to_string(step));
    if (speculative) {
      compare(actual.aux_hidden_states,
              expected.aux_hidden_states,
              "auxiliary hidden step=" + std::to_string(step));
    }
    for (int32_t layer = 0; layer < args.n_layers(); ++layer) {
      const std::string label =
          "layer=" + std::to_string(layer) + " step=" + std::to_string(step);
      if (args.layer_types()[layer] == "linear_attention") {
        compare(caches[layer].get_conv_cache(),
                reference_caches[layer].get_conv_cache(),
                "conv " + label);
        compare(caches[layer].get_ssm_cache(),
                reference_caches[layer].get_ssm_cache(),
                "ssm " + label);
      } else {
        compare(caches[layer].get_k_cache(),
                reference_caches[layer].get_k_cache(),
                "key " + label);
        compare(caches[layer].get_v_cache(),
                reference_caches[layer].get_v_cache(),
                "value " + label);
        compare(caches[layer].get_index_cache(),
                reference_caches[layer].get_index_cache(),
                "index " + label);
      }
    }
  }
  if (tp == 1 && cp == 2 && !speculative && baseline_directory.empty()) {
    check_gdn_pcp_padding(cp_context, caches.front(), reference_caches.front());
  }
  matched = baseline.finish() && matched;
  return matched && !::testing::Test::HasFailure() ? 0 : kExitMismatch;
}

// DP shards deliberately reuse local slot IDs with different token histories.
// A DP1 model sees their concatenated batch, with the same attention/expert
// shards, and supplies independent full-tensor and recurrent-state references.
// The local and merged BF16 batches use different GEMM shapes. After a 57/64
// DP2 TP4 EP8 thinking E2E pass (2026-10-22), allow 10% above the measured
// maximum abs(actual - expected) / (1 + abs(expected)). Existing baselines stay
// unchanged.
constexpr double kDpCrossLayoutTolerance = 0.007455942314117001;

int32_t run_dp_rank(Scenario scenario,
                    int32_t rank,
                    int32_t tp,
                    bool ep,
                    const std::vector<int32_t>& ports) {
  ::alarm(kChildTimeoutSeconds);
  const int32_t world = 2 * tp;
  if (Platform::device_count() < world) {
    return kExitSkip;
  }
  Device device(rank);
  device.set_device();
  triton_jit::JITKernel::initialize_backend();
  torch::NoGradGuard guard;
  KVCacheConfig::get_instance().block_size(kBlockSize);
  KVCacheConfig::get_instance().enable_prefix_cache(false);
  KVCacheConfig::get_instance().enable_in_batch_prefix_cache(false);
  const int32_t dp_rank = rank / tp;
  const int32_t tp_rank = rank % tp;
  ProcessGroup single(0, 1, device.unwrap());
  auto tp_group = create_process_group(tp_rank,
                                       tp,
                                       tp,
                                       ports[dp_rank],
                                       false,
                                       "127.0.0.1",
                                       "dp_test_tp",
                                       device.unwrap());
  auto dp_group = create_process_group(dp_rank,
                                       2,
                                       2,
                                       ports[2 + tp_rank],
                                       false,
                                       "127.0.0.1",
                                       "dp_test_dp",
                                       device.unwrap());
  auto world_group = create_process_group(rank,
                                          world,
                                          world,
                                          ports.back(),
                                          false,
                                          "127.0.0.1",
                                          "dp_test_world",
                                          device.unwrap());
  ParallelArgs parallel(rank, world, /*dp_size=*/2, tp_group.get());
  parallel.tp_size(tp);
  parallel.tp_group_ = tp_group.get();
  parallel.dp_local_process_group_ = dp_group.get();
  parallel.single_rank_group_ = &single;
  parallel.process_group_ = world_group.get();
  parallel.ep_size(ep ? world : 1);
  parallel.moe_tp_group_ = ep ? &single : tp_group.get();
  parallel.moe_ep_group_ = ep ? world_group.get() : &single;
  auto reference_parallel = parallel;
  reference_parallel.dp_size(1);
  reference_parallel.dp_local_process_group_ = nullptr;
  const bool draft = scenario == Scenario::MTP_DRAFT;
  const bool speculative = scenario == Scenario::SPEC_VERIFY;
  const int32_t stride = speculative ? 4 : 1;
  SpeculativeConfig::get_instance().num_speculative_tokens(
      scenario == Scenario::FORWARD ? 0 : 3);
  auto args = make_model_args();
  if (draft) {
    configure_qwen4_mtp_args(args, /*is_python_model=*/false);
  }
  auto options =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device.unwrap());
  bool matched = true;
  for (const bool graph : {false, true}) {
    ModelContext context(parallel, args, QuantArgs(), options);
    ModelContext reference_context(
        reference_parallel, args, QuantArgs(), options);
    Qwen4ExpForCausalLM holder(context);
    Qwen4ExpForCausalLM reference_holder(reference_context);
    holder->load_model(std::make_unique<RandomWeightLoader>(
        args, make_weights(device.unwrap(), args)));
    reference_holder->load_model(std::make_unique<RandomWeightLoader>(
        args, make_weights(device.unwrap(), args)));
    CountingQwen4 model(holder, options);
    CountingQwen4 reference(reference_holder, options);
    constexpr int64_t kPages = 8;
    const int32_t second_batch = scenario == Scenario::FORWARD ? 1 : 2;
    const int32_t local_batch = dp_rank == 0 ? 2 : second_batch;
    const int32_t sequence_offset = dp_rank == 0 ? 0 : 2;
    auto caches = make_caches(
        args, tp, 1 + local_batch * kPages, 1 + local_batch, stride, options);
    auto reference_caches = make_caches(args,
                                        tp,
                                        1 + (2 + second_batch) * kPages,
                                        3 + second_batch,
                                        stride,
                                        options);
    model.initialize_request_state(caches);
    reference.initialize_request_state(reference_caches);
    runtime::Options runtime;
    runtime.block_size(kBlockSize)
        .max_seqs_per_batch(8)
        .dp_size(2)
        .world_size(world)
        .num_speculative_tokens(scenario == Scenario::FORWARD ? 0 : 3)
        .enable_speculative_decode(scenario != Scenario::FORWARD)
        .is_draft_engine(draft)
        .enable_graph_aux_hidden_states(draft || speculative);
    mlu::MluGraphExecutorImpl executor(&model, args, device.unwrap(), runtime);
    executor.set_dp_process_group(dp_group.get());
    std::vector<std::vector<int32_t>> totals{
        {35, 7}, std::vector<int32_t>(second_batch, 13)};
    auto compare = [&](const torch::Tensor& actual,
                       const torch::Tensor& expected,
                       const std::string& label) {
      if (!actual.is_floating_point()) {
        const bool equal = torch::equal(actual, expected);
        EXPECT_TRUE(equal) << "DP integer state " << label;
        matched = equal && matched;
        return;
      }
      auto actual_values = actual.to(torch::kFloat32).flatten();
      auto expected_values = expected.to(torch::kFloat32).flatten();
      auto difference = (actual_values - expected_values).abs();
      auto normalized = difference / (1 + expected_values.abs());
      const bool close = torch::allclose(actual_values,
                                         expected_values,
                                         kDpCrossLayoutTolerance,
                                         kDpCrossLayoutTolerance);
      if (!close) {
        const int64_t index = normalized.argmax().item<int64_t>();
        LOG(ERROR) << std::setprecision(12) << "DP rank=" << dp_rank
                   << " graph=" << graph << " " << label
                   << " max_error=" << difference.max().item<float>()
                   << " required_tolerance=" << normalized[index].item<float>()
                   << " actual=" << actual_values[index].item<float>()
                   << " expected=" << expected_values[index].item<float>();
      }
      matched = close && matched;
    };
    for (int32_t step = 0; step < 5; ++step) {
      std::vector<StepPlan> plans;
      plans.reserve(2);
      std::vector<int32_t> counts;
      counts.reserve(2);
      StepPlan combined;
      combined.prefill = step == 0;
      combined.accepted = speculative && step > 0 ? 1 : 0;
      const bool mixed = scenario == Scenario::FORWARD && step == 3;
      for (int32_t dp = 0; dp < 2; ++dp) {
        std::vector<int32_t> queries = totals[dp];
        if (step > 0) {
          queries.assign(totals[dp].size(), mixed && dp == 0 ? 3 : stride);
          for (size_t seq = 0; seq < queries.size(); ++seq) {
            totals[dp][seq] += queries[seq];
            if (speculative && step > 1) {
              totals[dp][seq] -= stride - 1;
            }
          }
        }
        counts.emplace_back(std::accumulate(queries.begin(), queries.end(), 0));
        plans.emplace_back(
            StepPlan{queries, totals[dp], step == 0, combined.accepted});
        combined.query_lens.insert(
            combined.query_lens.end(), queries.begin(), queries.end());
        combined.total_lens.insert(
            combined.total_lens.end(), totals[dp].begin(), totals[dp].end());
      }
      auto params = make_params(plans[dp_rank], kPages, kPages, options);
      auto reference_params = make_params(combined, kPages, kPages, options);
      params.parallel.dp_global_token_nums = counts;
      params.parallel.dp_is_decode = {step > 0 && !mixed, step > 0};
      if (mixed) {
        reference_params.meta.batch_forward_type =
            BatchForwardType::CHUNKED_PREFILL;
        if (dp_rank == 0) {
          params.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
        }
      }
      auto all_tokens = make_tokens(counts[0] + counts[1], step, options);
      const int32_t offset = dp_rank == 0 ? 0 : counts[0];
      auto tokens = all_tokens.narrow(0, offset, counts[dp_rank]).clone();
      if (draft) {
        reference_params.embedding.input_embedding =
            make_draft_embedding(counts[0] + counts[1], step, options);
        params.embedding.input_embedding =
            reference_params.embedding.input_embedding
                .narrow(0, offset, counts[dp_rank])
                .clone();
      }
      auto expected = reference.forward(all_tokens,
                                        make_positions(combined, options),
                                        reference_caches,
                                        reference_params);
      const int64_t calls = model.calls_;
      auto positions = make_positions(plans[dp_rank], options);
      auto actual = graph ? executor.run(tokens, positions, caches, params)
                          : model.forward(tokens, positions, caches, params);
      device.synchronize_default_stream();
      compare(actual.hidden_states,
              expected.hidden_states.narrow(0, offset, counts[dp_rank]),
              "hidden step=" + std::to_string(step));
      if (draft || speculative) {
        compare(actual.aux_hidden_states,
                expected.aux_hidden_states.narrow(0, offset, counts[dp_rank]),
                "aux step=" + std::to_string(step));
      }
      if (graph && step == 2) {
        // Stateful grouped graphs require equal DP token counts. Uneven
        // batches must use the existing eager path consistently on all ranks.
        const int64_t expected_calls = calls + (counts[0] != counts[1] ? 1 : 0);
        EXPECT_EQ(model.calls_, expected_calls);
        matched = matched && model.calls_ == expected_calls;
      }
      for (size_t layer = 0; layer < caches.size(); ++layer) {
        for (const auto& entry : caches[layer].get_cache_tensors()) {
          const auto reference_tensors =
              reference_caches[layer].get_cache_tensors();
          auto it = std::find_if(
              reference_tensors.begin(),
              reference_tensors.end(),
              [&](const auto& other) { return other.role == entry.role; });
          CHECK(it != reference_tensors.end());
          const int64_t rows = entry.sequence_scoped
                                   ? entry.tensor.size(0) / (local_batch + 1)
                                   : kPages;
          const int64_t first = entry.sequence_scoped ? rows : 1;
          compare(entry.tensor.narrow(0, first, local_batch * rows),
                  it->tensor.narrow(
                      0, first + sequence_offset * rows, local_batch * rows),
                  std::string("cache ") + entry.role.to_string() +
                      " step=" + std::to_string(step));
        }
      }
    }
    // An empty shard still joins every expert collective, but its complete
    // cache storage (including padding) must remain byte-for-byte unchanged.
    {
      std::vector<torch::Tensor> snapshots;
      snapshots.reserve(caches.size() * 6);
      for (const auto& cache : caches) {
        for (const auto& entry : cache.get_cache_tensors()) {
          snapshots.emplace_back(entry.tensor.clone());
        }
      }
      StepPlan active{{stride}, {totals[1][0] + 1}, false, speculative ? 1 : 0};
      auto params = dp_rank == 0 ? ModelInputParams()
                                 : make_params(active, kPages, kPages, options);
      params.parallel.dp_global_token_nums = {0, stride};
      params.parallel.dp_is_decode = {1, 1};
      auto tokens = make_tokens(dp_rank == 0 ? 1 : stride, 8, options);
      auto positions = dp_rank == 0 ? torch::zeros_like(tokens)
                                    : make_positions(active, options);
      if (draft && dp_rank != 0) {
        params.embedding.input_embedding =
            make_draft_embedding(stride, 8, options);
      }
      auto output = executor.run(tokens, positions, caches, params);
      CHECK(output.hidden_states.isfinite().all().item<bool>());
      if (dp_rank == 0) {
        size_t index = 0;
        for (const auto& cache : caches) {
          for (const auto& entry : cache.get_cache_tensors()) {
            const bool unchanged =
                torch::equal(entry.tensor, snapshots[index++]);
            EXPECT_TRUE(unchanged)
                << "Idle DP cache changed: " << entry.role.to_string();
            matched = unchanged && matched;
          }
        }
      }
    }
  }
  return matched ? 0 : kExitMismatch;
}

void run_dp_case_forked(Scenario scenario, int32_t tp, bool ep) {
  std::vector<int32_t> ports;
  ports.reserve(tp + 3);
  while (ports.size() < static_cast<size_t>(tp + 3)) {
    const int32_t port = net::get_local_free_port();
    ASSERT_GT(port, 0);
    if (std::find(ports.begin(), ports.end(), port) == ports.end()) {
      ports.emplace_back(port);
    }
  }
  std::vector<pid_t> children;
  children.reserve(2 * tp);
  for (int32_t rank = 0; rank < 2 * tp; ++rank) {
    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
      exit_child([&] { return run_dp_rank(scenario, rank, tp, ep, ports); });
    }
    children.emplace_back(child);
  }
  wait_for_ranks(children);
}

void run_cp_case_forked(int32_t tp,
                        int32_t cp,
                        bool ep,
                        bool speculative,
                        bool frozen_baseline,
                        bool pd_state) {
  std::string baseline_directory;
  bool record_baseline = false;
  const std::string layout = "cp" + std::to_string(cp) + "_tp" +
                             std::to_string(tp) + "_ep" +
                             std::to_string(ep ? tp * cp : 1) + "_spec" +
                             std::to_string(speculative ? 3 : 0);
  if (frozen_baseline) {
    const char* root = std::getenv("XLLM_QWEN4_CP_BASELINE_DIR");
    const char* mode = std::getenv("XLLM_QWEN4_CP_BASELINE_MODE");
    if (root == nullptr && mode == nullptr) {
      GTEST_SKIP() << "No frozen Qwen4 CP baseline configured";
    }
    ASSERT_NE(root, nullptr) << "Set XLLM_QWEN4_CP_BASELINE_DIR";
    ASSERT_NE(std::string(root), "");
    const std::string mode_name = mode == nullptr ? "verify" : mode;
    ASSERT_TRUE(mode_name == "verify" || mode_name == "record");
    record_baseline = mode_name == "record";
    baseline_directory = std::string(root) + "/" + layout;
    if (record_baseline) {
      const char* provenance = std::getenv("XLLM_QWEN4_CP_BASELINE_PROVENANCE");
      ASSERT_NE(provenance, nullptr)
          << "Provide a file recording revision, hardware, library versions "
             "and successful E2E validation evidence";
      std::ifstream source(provenance);
      ASSERT_TRUE(source.good());
      std::ostringstream contents;
      contents << source.rdbuf();
      ASSERT_FALSE(contents.str().empty());
      std::filesystem::create_directories(root);
      ASSERT_TRUE(std::filesystem::create_directory(baseline_directory))
          << "Refusing to overwrite baseline: " << baseline_directory;
      std::ofstream metadata(baseline_directory + "/provenance.txt");
      metadata << "qwen4_cp_baseline_v1\n"
               << layout << '\n'
               << "weight_seed=" << kWeightSeed << '\n'
               << contents.str();
      metadata.flush();
      ASSERT_TRUE(metadata.good());
    } else {
      ASSERT_TRUE(std::filesystem::exists(baseline_directory + "/COMPLETE"))
          << "Missing or incomplete baseline: " << baseline_directory;
      std::ifstream metadata(baseline_directory + "/provenance.txt");
      std::string schema;
      std::string recorded_layout;
      std::string seed;
      ASSERT_TRUE(static_cast<bool>(std::getline(metadata, schema)));
      ASSERT_TRUE(static_cast<bool>(std::getline(metadata, recorded_layout)));
      ASSERT_TRUE(static_cast<bool>(std::getline(metadata, seed)));
      ASSERT_EQ(schema, "qwen4_cp_baseline_v1");
      ASSERT_EQ(recorded_layout, layout);
      ASSERT_EQ(seed, "weight_seed=" + std::to_string(kWeightSeed));
    }
  }
  std::vector<int32_t> ports;
  ports.reserve(cp + tp + 1);
  while (ports.size() < static_cast<size_t>(cp + tp + 1)) {
    const int32_t port = net::get_local_free_port();
    ASSERT_GT(port, 0);
    if (std::find(ports.begin(), ports.end(), port) == ports.end()) {
      ports.emplace_back(port);
    }
  }
  std::vector<pid_t> children;
  children.reserve(tp * cp);
  for (int32_t rank = 0; rank < tp * cp; ++rank) {
    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
      exit_child([&] {
        return run_cp_rank(rank,
                           tp,
                           cp,
                           ep,
                           ports,
                           speculative,
                           baseline_directory,
                           record_baseline,
                           pd_state);
      });
    }
    children.emplace_back(child);
  }
  wait_for_ranks(children);
  if (record_baseline && !::testing::Test::IsSkipped() &&
      !::testing::Test::HasFailure()) {
    std::ofstream complete(baseline_directory + "/COMPLETE");
    complete << "All ranks passed cross-layout validation and recording.\n";
    complete.flush();
    ASSERT_TRUE(complete.good());
  }
}

// Exercise the same registered tensors used by PD, including a different
// destination slot and repeated handoffs into a slot retained by graph replay.
int32_t run_pd_state_handoff(bool graph,
                             bool corrupt_length = false,
                             bool speculative = false) {
  ::alarm(kChildTimeoutSeconds);
  Device device(0);
  device.set_device();
  triton_jit::JITKernel::initialize_backend();
  torch::NoGradGuard guard;
  KVCacheConfig::get_instance().block_size(kBlockSize);
  KVCacheConfig::get_instance().enable_prefix_cache(false);
  KVCacheConfig::get_instance().enable_in_batch_prefix_cache(false);
  SpeculativeConfig::get_instance().num_speculative_tokens(speculative ? 3 : 0);
  SchedulerConfig::get_instance().max_seqs_per_batch(8);
  ProcessGroup group(0, 1, device.unwrap());
  ParallelArgs parallel(0, 1, 1, &group);
  parallel.tp_group_ = &group;
  parallel.single_rank_group_ = &group;
  parallel.moe_tp_group_ = &group;
  auto args = make_model_args();
  args.tie_word_embeddings(true);
  if (graph && !speculative) {
    // Capture a PLE on a full-attention layer after an earlier QSA segment.
    args.layer_types({"linear_attention", "full_attention", "full_attention"});
    args.ple_layer_ids({3});
  }
  auto options =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device.unwrap());
  ModelContext context(parallel, args, QuantArgs(), options);
  Qwen4ExpForCausalLM source_holder(context);
  Qwen4ExpForCausalLM destination_holder(context);
  Qwen4ExpForCausalLM resumed_holder(context);
  auto weights = make_weights(device.unwrap(), args);
  weights["lm_head.weight"] =
      weights.at("model.language_model.embed_tokens.weight");
  source_holder->load_model(
      std::make_unique<RandomWeightLoader>(args, weights));
  weights.erase("lm_head.weight");
  destination_holder->load_model(
      std::make_unique<RandomWeightLoader>(args, weights));
  resumed_holder->load_model(
      std::make_unique<RandomWeightLoader>(args, std::move(weights)));
  if (!torch::equal(source_holder->get_lm_head()->weight(),
                    destination_holder->get_lm_head()->weight())) {
    LOG(ERROR) << "Tied target head differs from explicit checkpoint weight";
    return kExitMismatch;
  }
  CountingQwen4 resumed(resumed_holder, options);
  CountingQwen4 source(source_holder, options);
  CountingQwen4 destination(destination_holder, options);
  constexpr int64_t kPages = 160;
  const int64_t stride = speculative ? 4 : 1;
  auto source_caches = make_caches(args, 1, kPages + 1, 3, stride, options);
  auto destination_caches =
      make_caches(args, 1, kPages + 1, 3, stride, options);
  auto resumed_caches = make_caches(args, 1, kPages + 1, 3, stride, options);
  resumed.initialize_request_state(resumed_caches);
  source.initialize_request_state(source_caches);
  destination.initialize_request_state(destination_caches);
  runtime::Options runtime;
  runtime.block_size(kBlockSize)
      .max_seqs_per_batch(8)
      .num_speculative_tokens(speculative ? 3 : 0)
      .enable_speculative_decode(speculative)
      .enable_graph_aux_hidden_states(speculative);
  mlu::MluGraphExecutorImpl executor(
      &destination, args, device.unwrap(), runtime);
  // Repeating a length with different tokens catches stale map entries even
  // when a length-only cache validation would succeed.
  int64_t request_index = 0;
  for (int32_t prompt_length : {3, 517, 517, 2177}) {
    int32_t processed = 0;
    while (processed < prompt_length) {
      const int32_t count = std::min(512, prompt_length - processed);
      StepPlan step{{count}, {processed + count}, processed == 0, 0};
      auto params = make_params(step, kPages, kPages, options);
      if (processed > 0) {
        params.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
      }
      source.forward(
          make_tokens(count, request_index * 31 + processed, options),
          make_positions(step, options),
          source_caches,
          params);
      processed += count;
    }
    for (size_t layer = 0; layer < source_caches.size(); ++layer) {
      const auto source_tensors = source_caches[layer].get_cache_tensors();
      const auto destination_tensors =
          destination_caches[layer].get_cache_tensors();
      CHECK_EQ(source_tensors.size(), destination_tensors.size());
      for (size_t index = 0; index < source_tensors.size(); ++index) {
        CHECK(source_tensors[index].role == destination_tensors[index].role);
        if (source_tensors[index].sequence_scoped) {
          const int64_t rows =
              source_tensors[index].role == KVCacheTensorRole::SSM ? stride : 1;
          destination_tensors[index]
              .tensor.narrow(0, 2 * rows, rows)
              .copy_(source_tensors[index].tensor.narrow(0, rows, rows));
          continue;
        }
        destination_tensors[index].tensor.copy_(source_tensors[index].tensor);
      }
    }
    if (corrupt_length) {
      destination_caches.at(args.ple_layer_ids().front() - 1)
          .get_request_state(KVCacheTensorRole::PLE_LENGTH)[2]
          .fill_(-1);
    }
    device.synchronize_default_stream();
    int32_t committed = prompt_length;
    int32_t accepted = 1;
    for (int32_t decode_step = 1; decode_step <= 5; ++decode_step) {
      StepPlan step{{static_cast<int32_t>(stride)},
                    {committed + static_cast<int32_t>(stride)},
                    false,
                    speculative ? accepted : 0};
      auto params = make_params(step, kPages, kPages, options);
      auto tokens =
          make_tokens(stride, request_index * 31 + decode_step, options);
      auto positions = make_positions(step, options);
      auto expected = source.forward(tokens, positions, source_caches, params);
      // First consume the transferred slot in place, then alternate slots on
      // replay. The fifth step leaves committed state in slot 2 for handoff.
      const int32_t write_slot = decode_step % 2 == 0 ? 1 : 2;
      const int32_t read_slot = decode_step == 1 ? 2 : 3 - write_slot;
      params.embedding.linear_state_ids = {write_slot};
      params.embedding.linear_state_read_ids = {read_slot};
      params.embedding.linear_state_indices.fill_(write_slot);
      auto actual =
          graph ? executor.run(tokens, positions, destination_caches, params)
                : destination.forward(
                      tokens, positions, destination_caches, params);
      device.synchronize_default_stream();
      CHECK(torch::allclose(actual.hidden_states.to(torch::kFloat32),
                            expected.hidden_states.to(torch::kFloat32),
                            kTolerance,
                            kTolerance))
          << "PD handoff mismatch, graph=" << graph
          << " request=" << request_index << " step=" << decode_step;
      accepted = speculative ? (decode_step % 4 + 1) : 1;
      committed += accepted;
    }
    // Migrate the committed decode state again, including after graph replay.
    // The next token must match the uninterrupted source execution.
    for (size_t layer = 0; layer < destination_caches.size(); ++layer) {
      const auto from = destination_caches[layer].get_cache_tensors();
      const auto to = resumed_caches[layer].get_cache_tensors();
      CHECK_EQ(from.size(), to.size());
      for (size_t index = 0; index < from.size(); ++index) {
        CHECK(from[index].role == to[index].role);
        if (from[index].sequence_scoped) {
          const int64_t rows =
              from[index].role == KVCacheTensorRole::SSM ? stride : 1;
          to[index]
              .tensor.narrow(0, rows, rows)
              .copy_(from[index].tensor.narrow(0, 2 * rows, rows));
          continue;
        }
        to[index].tensor.copy_(from[index].tensor);
      }
    }
    StepPlan step{{static_cast<int32_t>(stride)},
                  {committed + static_cast<int32_t>(stride)},
                  false,
                  speculative ? accepted : 0};
    auto params = make_params(step, kPages, kPages, options);
    auto tokens = make_tokens(stride, request_index * 31 + 6, options);
    auto positions = make_positions(step, options);
    auto expected = source.forward(tokens, positions, source_caches, params);
    auto actual = resumed.forward(tokens, positions, resumed_caches, params);
    device.synchronize_default_stream();
    CHECK(torch::allclose(actual.hidden_states.to(torch::kFloat32),
                          expected.hidden_states.to(torch::kFloat32),
                          kTolerance,
                          kTolerance))
        << "PD committed decode state was not transferable, graph=" << graph
        << " request=" << request_index;
    ++request_index;
  }
  return 0;
}

void run_pd_state_handoff_case_forked(bool graph,
                                      bool corrupt_length = false,
                                      bool speculative = false) {
  const pid_t child = ::fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    exit_child([&] {
      return run_pd_state_handoff(graph, corrupt_length, speculative);
    });
  }
  int32_t status = 0;
  pid_t waited = -1;
  do {
    waited = ::waitpid(child, &status, 0);
  } while (waited < 0 && errno == EINTR);
  ASSERT_EQ(waited, child);
  if (corrupt_length) {
    ASSERT_TRUE(WIFSIGNALED(status));
    EXPECT_EQ(WTERMSIG(status), SIGABRT);
    return;
  }
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

}  // namespace

void run_pd_state_handoff_forked(bool graph,
                                 bool corrupt_length,
                                 bool speculative) {
  run_pd_state_handoff_case_forked(graph, corrupt_length, speculative);
}

void run_forked(Scenario scenario,
                int32_t tp,
                bool history_boundary,
                bool pd_state,
                bool expanded_replay) {
  run_scenario_forked(
      scenario, tp, history_boundary, pd_state, expanded_replay);
}

void run_dp_forked(Scenario scenario, int32_t tp, bool ep) {
  run_dp_case_forked(scenario, tp, ep);
}

void run_cp_forked(int32_t tp,
                   int32_t cp,
                   bool ep,
                   bool speculative,
                   bool frozen_baseline,
                   bool pd_state) {
  run_cp_case_forked(tp, cp, ep, speculative, frozen_baseline, pd_state);
}

CpTensorBaseline::CpTensorBaseline(std::string directory,
                                   bool record,
                                   int32_t rank)
    : directory_(std::move(directory)), record_(record) {
  if (directory_.empty()) {
    return;
  }
  directory_ += "/rank_" + std::to_string(rank);
  if (record_) {
    CHECK(std::filesystem::create_directory(directory_));
    manifest_output_.open(directory_ + "/tensors.txt");
    CHECK(manifest_output_.good());
  } else {
    manifest_input_.open(directory_ + "/tensors.txt");
    CHECK(manifest_input_.good()) << "Missing tensor manifest: " << directory_;
  }
}

bool CpTensorBaseline::check(const torch::Tensor& tensor,
                             const std::string& label) {
  if (directory_.empty()) {
    return true;
  }
  const torch::Tensor actual = tensor.detach().cpu().contiguous();
  if (torch::isFloatingType(actual.scalar_type()) &&
      !torch::isfinite(actual).all().item<bool>()) {
    LOG(ERROR) << "Nonfinite CP baseline tensor: " << label;
    return false;
  }
  const std::string path =
      directory_ + "/tensor_" + std::to_string(count_++) + ".pt";
  if (record_) {
    torch::save(actual, path);
    manifest_output_ << label << '\n';
    return manifest_output_.good();
  }
  std::string expected_label;
  if (!std::getline(manifest_input_, expected_label) ||
      expected_label != label) {
    LOG(ERROR) << "CP baseline tensor order/name changed: " << label;
    return false;
  }
  torch::Tensor expected;
  torch::load(expected, path);
  if (actual.scalar_type() != expected.scalar_type() ||
      actual.sizes() != expected.sizes()) {
    LOG(ERROR) << "CP baseline shape/dtype changed: " << label;
    return false;
  }
  const bool floating = torch::isFloatingType(actual.scalar_type());
  const bool close = floating
                         ? torch::isfinite(expected).all().item<bool>() &&
                               torch::allclose(actual.to(torch::kFloat64),
                                               expected.to(torch::kFloat64),
                                               kCpRegressionTolerance,
                                               kCpRegressionTolerance)
                         : torch::equal(actual, expected);
  if (!close) {
    LOG(ERROR) << "CP frozen baseline mismatch: " << path << " " << label
               << " max_abs_error="
               << (actual.to(torch::kFloat64) - expected.to(torch::kFloat64))
                      .abs()
                      .max()
                      .item<double>();
  }
  return close;
}

bool CpTensorBaseline::finish() {
  if (directory_.empty()) {
    return true;
  }
  if (record_) {
    manifest_output_.flush();
    return manifest_output_.good() && count_ > 0;
  }
  std::string extra;
  const bool complete = count_ > 0 && !std::getline(manifest_input_, extra) &&
                        manifest_input_.eof();
  if (!complete) {
    LOG(ERROR) << "CP baseline tensor coverage changed: " << directory_;
  }
  return complete;
}

}  // namespace xllm::mlu::model
