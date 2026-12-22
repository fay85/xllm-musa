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

#include <cnrt.h>
#include <framework/core/MLUEvent.h>
#include <framework/core/MLUStream.h>
#include <framework/core/stream_guard.h>
#include <framework/graphs/MLUGraph.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/framework/kv_cache/kv_cache.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/model_context.h"
#include "core/framework/parallel_state/parallel_args.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ops.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ple.h"
#include "core/platform/device.h"
#include "core/platform/platform.h"
#include "layers/mlu/qwen4_exp_ple_test_utils.h"

namespace xllm::layer {
namespace {

constexpr int64_t kHiddenSize = 512;
constexpr int64_t kStreams = 4;
constexpr int64_t kResidualWidth = kHiddenSize * kStreams;
constexpr int64_t kNgramSize = 3;
constexpr int64_t kHeadsPerNgram = 2;
constexpr int64_t kEmbeddingHeads = (kNgramSize - 1) * kHeadsPerNgram;
constexpr int64_t kShardRows = 64;
constexpr int64_t kShardColumns = 8;
constexpr int64_t kEmbeddingWidth = kEmbeddingHeads * kShardColumns;
constexpr int64_t kEos = 2;
constexpr double kNormEps = 1e-6;
using Weights = std::unordered_map<std::string, torch::Tensor>;

ModelArgs make_args() {
  ModelArgs args;
  args.hidden_size(kHiddenSize);
  args.hc_mult(kStreams);
  args.ngram_size(kNgramSize);
  args.heads_per_ngram(kHeadsPerNgram);
  args.split_ngram_parts(2);
  args.ple_conv_kernel_size(4);
  args.rms_norm_eps(kNormEps);
  args.eos_token_id(kEos);
  args.dtype("bfloat16");
  return args;
}

torch::Tensor projection_weight(int64_t outputs, int64_t seed) {
  // One nonzero coefficient per output makes projections independent of the
  // GEMM row count, so whole-prefix and packed-batch references compare bits.
  torch::Tensor weight = torch::zeros({outputs, kEmbeddingWidth});
  torch::Tensor rows = torch::arange(outputs, torch::kLong);
  torch::Tensor columns = (rows * 3 + seed).remainder(kEmbeddingWidth);
  torch::Tensor coefficients = (rows.remainder(7) + 1).to(torch::kFloat32) / 64;
  weight.index_put_({rows, columns}, coefficients);
  return weight.to(torch::kBFloat16);
}

Weights make_weights() {
  Weights weights;
  weights.emplace("key_proj.weight", projection_weight(kResidualWidth, 3));
  weights.emplace("value_proj.weight", projection_weight(kHiddenSize, 7));
  const torch::Tensor norm =
      ((torch::arange(kResidualWidth).remainder(17) - 8).to(torch::kFloat32) /
       128)
          .to(torch::kBFloat16);
  weights.emplace("norm_key.weight", norm);
  weights.emplace("norm_query.weight", -norm);
  weights.emplace("norm_conv.weight", norm / 2);
  weights.emplace("conv1d.weight",
                  ((torch::arange(kResidualWidth * 4).remainder(7) + 1)
                       .to(torch::kFloat32) /
                   32)
                      .reshape({kResidualWidth, 1, 4})
                      .to(torch::kBFloat16));
  weights.emplace("ple_embedding.layer_multipliers",
                  torch::tensor({1, 1000003, 1000033}, torch::kLong));
  weights.emplace("ple_embedding.ngram_heads_vocab_sizes",
                  torch::full({kEmbeddingHeads}, kShardRows, torch::kLong));
  weights.emplace(
      "ple_embedding.ngram_heads_offsets",
      torch::tensor(std::vector<int64_t>{0, kShardRows, 0, kShardRows},
                    torch::kLong));
  for (int64_t shard = 0; shard < 2; ++shard) {
    weights.emplace("ple_embedding.ngram_embedding.shard_" +
                        std::to_string(shard) + ".weight",
                    ((torch::arange(kShardRows * kShardColumns) + shard * 19)
                         .remainder(31)
                         .to(torch::kFloat32) -
                     15)
                        .div(16)
                        .reshape({kShardRows, kShardColumns})
                        .to(torch::kBFloat16));
  }
  return weights;
}

bool equal_bytes(const torch::Tensor& actual, const torch::Tensor& expected) {
  if (actual.scalar_type() != expected.scalar_type() ||
      actual.sizes() != expected.sizes()) {
    return false;
  }
  const torch::Tensor left = actual.to(torch::kCPU).contiguous();
  const torch::Tensor right = expected.to(torch::kCPU).contiguous();
  const size_t bytes = static_cast<size_t>(left.numel()) * left.element_size();
  return std::memcmp(left.data_ptr(), right.data_ptr(), bytes) == 0;
}

// Match the existing model's FP32 sum and twelve evenly spaced samples.
// Full-tensor/history errors are recorded separately by the device-chain tests.
torch::Tensor model_metrics(const torch::Tensor& value) {
  const torch::Tensor host =
      value.to(torch::kCPU, torch::kFloat32).flatten().contiguous();
  std::vector<float> metrics;
  metrics.reserve(13);
  metrics.emplace_back(host.sum().item<float>());
  const float* data = host.const_data_ptr<float>();
  for (int64_t index = 0; index < 12; ++index) {
    metrics.emplace_back(data[index * (host.numel() - 1) / 11]);
  }
  return torch::tensor(metrics);
}

struct AcceptedRequest {
  std::vector<int64_t> tokens;
  torch::Tensor hidden;
};

struct Step {
  int32_t query_length;
  std::vector<int64_t> requests;
  std::vector<int32_t> slots;
  std::vector<int64_t> tokens;
  std::vector<int32_t> accepted;
  std::vector<int32_t> read_slots;
  int64_t hidden_marker;
};

class ReplayBucket final {
 public:
  ReplayBucket(Qwen4ExpPLEImpl& ple,
               const ModelInputParams& params,
               const torch::Tensor& tokens,
               const torch::Tensor& hidden,
               bool add_outer_residual)
      : ple_(ple),
        state_(ple.create_ple_decode_state(params, tokens.numel())),
        tokens_(tokens.clone()),
        hidden_(hidden.clone()),
        add_outer_residual_(add_outer_residual) {
    ple_.prepare_ple_decode(*state_, params);
    ple_.prefetch_ple_decode(*state_, tokens_);
    forward(params);
    // Deliberately no warmup synchronize/finish: capture starts while the
    // prelaunch stream may still be producing the first embedding payload.
    const torch_mlu::MLUStream caller = torch_mlu::getCurrentMLUStream();
    const torch_mlu::MLUStream capture = torch_mlu::getStreamFromPool(
        /*isHighPriority=*/false, hidden_.get_device());
    torch_mlu::MLUEvent inputs_ready;
    inputs_ready.place(caller);
    inputs_ready.wait(capture);
    {
      torch_mlu::mlu::MLUStreamGuard guard(capture);
      graph_.capture_begin(/*pool=*/{0, 0}, cnrtQueueCaptureModeRelaxed);
      ple_.prefetch_ple_decode(*state_, tokens_);
      output_ = forward(params);
      graph_.capture_end();
    }
    torch_mlu::MLUEvent capture_ready;
    capture_ready.place(capture);
    capture_ready.wait(caller);
  }

  torch::Tensor run(const ModelInputParams& params,
                    const torch::Tensor& tokens,
                    const torch::Tensor& hidden) {
    tokens_.copy_(tokens);
    hidden_.copy_(hidden);
    ple_.prepare_ple_decode(*state_, params);
    graph_.replay();
    ple_.finish_ple_decode(*state_);
    return output_.clone();
  }

 private:
  torch::Tensor forward(const ModelInputParams& params) {
    return add_outer_residual_
               ? ple_.forward_with_residual(
                     hidden_, tokens_, cache_, params, state_.get())
               : ple_.forward(hidden_, tokens_, cache_, params, state_.get());
  }

  Qwen4ExpPLEImpl& ple_;
  std::shared_ptr<Qwen4ExpPLEImpl::DecodeState> state_;
  KVCache cache_;
  torch::Tensor tokens_;
  torch::Tensor hidden_;
  torch::Tensor output_;
  torch_mlu::MLUGraph graph_;
  bool add_outer_residual_;
};

class PleStateHarness final {
 public:
  explicit PleStateHarness(torch::TensorOptions options,
                           bool add_outer_residual = false)
      : options_(std::move(options)),
        weights_(make_weights()),
        add_outer_residual_(add_outer_residual) {
    ModelContext context(ParallelArgs(/*rank=*/0, /*world_size=*/1, nullptr),
                         make_args(),
                         QuantArgs(),
                         options_);
    ple_ = std::make_unique<Qwen4ExpPLEImpl>(context);
    ple_->load_state_dict(StateDict(weights_));
    ple_->verify_loaded_weights("test.ple.");
    key_norm_.load_weight(
        weights_.at("norm_key.weight").to(options_), kHiddenSize, kNormEps);
    query_norm_.load_weight(
        weights_.at("norm_query.weight").to(options_), kHiddenSize, kNormEps);
    conv_norm_.load_weight(
        weights_.at("norm_conv.weight").to(options_), kHiddenSize, kNormEps);
    embedding_table_ = torch::cat(
        {weights_.at("ple_embedding.ngram_embedding.shard_0.weight"),
         weights_.at("ple_embedding.ngram_embedding.shard_1.weight")},
        /*dim=*/0);
  }

  void run_step(const Step& step) {
    const int64_t batch = static_cast<int64_t>(step.requests.size());
    const int64_t query = step.query_length;
    ASSERT_EQ(step.slots.size(), step.requests.size());
    ASSERT_EQ(step.accepted.size(), step.requests.size());
    ASSERT_EQ(step.tokens.size(), static_cast<size_t>(batch * query));
    ModelInputParams params;
    params.meta.num_sequences = static_cast<int32_t>(batch);
    params.meta.batch_forward_type = BatchForwardType::DECODE;
    params.meta.q_max_seq_len = step.query_length;
    params.meta.num_speculative_tokens = step.query_length - 1;
    params.embedding.linear_state_ids = step.slots;
    params.embedding.linear_state_read_ids = step.read_slots;
    params.attention.host.q_seq_lens.assign(batch, step.query_length);
    params.attention.host.kv_seq_lens.reserve(batch);
    std::vector<torch::Tensor> expected;
    expected.reserve(batch);
    std::vector<AcceptedRequest> proposed;
    proposed.reserve(batch);
    const torch::Tensor cpu_hidden =
        ((torch::arange(batch * query * kResidualWidth) +
          step.hidden_marker * 29)
             .remainder(97)
             .to(torch::kFloat32) -
         48)
            .div(32)
            .reshape({batch * query, kResidualWidth})
            .to(torch::kBFloat16);
    for (int64_t seq = 0; seq < batch; ++seq) {
      AcceptedRequest full;
      const int64_t request = step.requests[seq];
      if (request >= 0) {
        full = requests_[request];
      }
      const int64_t prefix = static_cast<int64_t>(full.tokens.size());
      params.attention.host.kv_seq_lens.emplace_back(
          static_cast<int32_t>(prefix + query));
      full.tokens.insert(full.tokens.end(),
                         step.tokens.begin() + seq * query,
                         step.tokens.begin() + (seq + 1) * query);
      const torch::Tensor chunk = cpu_hidden.slice(
          /*dim=*/0, seq * query, (seq + 1) * query);
      full.hidden = full.hidden.defined()
                        ? torch::cat({full.hidden, chunk}, /*dim=*/0)
                        : chunk.clone();
      expected.emplace_back(full_prefix(full).slice(/*dim=*/0, prefix).clone());
      proposed.emplace_back(std::move(full));
    }
    const torch::Tensor tokens =
        torch::tensor(step.tokens, torch::kLong).to(options_.device());
    const torch::Tensor hidden = cpu_hidden.to(options_);
    const int64_t bucket_key = batch * 8 + query;
    auto bucket = buckets_.find(bucket_key);
    if (bucket == buckets_.end()) {
      bucket =
          buckets_
              .emplace(bucket_key,
                       std::make_unique<ReplayBucket>(
                           *ple_, params, tokens, hidden, add_outer_residual_))
              .first;
    }
    const torch::Tensor actual = bucket->second->run(params, tokens, hidden);
    const torch::Tensor inner = torch::cat(expected, /*dim=*/0);
    const torch::Tensor reference =
        add_outer_residual_ ? hidden + inner : inner;
    ASSERT_TRUE(equal_bytes(actual, reference))
        << "B=" << batch << " Q=" << query
        << " hidden marker=" << step.hidden_marker;
    for (int64_t seq = 0; seq < batch; ++seq) {
      if (step.requests[seq] < 0) {
        continue;
      }
      const int64_t accepted = query == 4 ? step.accepted[seq] : query;
      ASSERT_GE(accepted, 0);
      ASSERT_LE(accepted, query);
      AcceptedRequest& full = proposed[seq];
      const int64_t retained =
          static_cast<int64_t>(full.tokens.size()) - query + accepted;
      // Keep only the independently accepted logical prefix. No production
      // token/conv checkpoint, physical slot, or DecodeState view is inspected.
      full.tokens.resize(retained);
      full.hidden = full.hidden.slice(/*dim=*/0, /*start=*/0, retained).clone();
      requests_.insert_or_assign(step.requests[seq], std::move(full));
    }
  }

 private:
  torch::Tensor full_prefix(const AcceptedRequest& request) const {
    const torch::Tensor tokens = torch::tensor(request.tokens, torch::kLong);
    const torch::Tensor indices = qwen4_exp::reference_ngram_indices(
        tokens,
        torch::full({kNgramSize - 1}, kEos, torch::kLong),
        weights_.at("ple_embedding.layer_multipliers"),
        weights_.at("ple_embedding.ngram_heads_vocab_sizes"),
        weights_.at("ple_embedding.ngram_heads_offsets"),
        kHeadsPerNgram,
        kEos);
    const int64_t count = tokens.numel();
    const torch::Tensor embeddings =
        embedding_table_.index_select(/*dim=*/0, indices.flatten())
            .reshape({count, kEmbeddingWidth})
            .to(options_);
    const torch::Tensor keys =
        key_norm_
            .forward(torch::linear(embeddings,
                                   weights_.at("key_proj.weight").to(options_)))
            .reshape({count, kStreams, kHiddenSize});
    const torch::Tensor queries =
        query_norm_.forward(request.hidden.to(options_))
            .reshape({count, kStreams, kHiddenSize});
    torch::Tensor gate = (keys * queries).sum(/*dim=*/-1, /*keepdim=*/true) /
                         std::sqrt(static_cast<double>(kHiddenSize));
    gate = torch::sqrt(gate.abs().clamp_min(1e-6)) * gate.sign();
    const torch::Tensor values =
        (torch::sigmoid(gate) *
         torch::linear(embeddings,
                       weights_.at("value_proj.weight").to(options_))
             .unsqueeze(/*dim=*/1))
            .flatten(/*start_dim=*/1);
    const torch::Tensor normalized = conv_norm_.forward(values);
    const torch::Tensor history =
        torch::cat({torch::zeros({9, kResidualWidth}, options_), normalized},
                   /*dim=*/0);
    const torch::Tensor weight = weights_.at("conv1d.weight")
                                     .select(/*dim=*/1, /*index=*/0)
                                     .to(options_.device(), torch::kFloat32);
    torch::Tensor conv =
        torch::zeros_like(values, values.options().dtype(torch::kFloat32));
    for (int64_t tap = 0; tap < 4; ++tap) {
      conv +=
          history.slice(/*dim=*/0, tap * kNgramSize, tap * kNgramSize + count)
              .to(torch::kFloat32) *
          weight.select(/*dim=*/1, tap);
    }
    return values + torch::silu(conv.to(values.scalar_type()));
  }

  torch::TensorOptions options_;
  Weights weights_;
  std::unique_ptr<Qwen4ExpPLEImpl> ple_;
  qwen4_exp::GroupedNorm key_norm_;
  qwen4_exp::GroupedNorm query_norm_;
  qwen4_exp::GroupedNorm conv_norm_;
  torch::Tensor embedding_table_;
  bool add_outer_residual_;
  std::unordered_map<int64_t, AcceptedRequest> requests_;
  std::unordered_map<int64_t, std::unique_ptr<ReplayBucket>> buckets_;
};

class Qwen4ExpPleStateTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (Platform::device_count() < 1) {
      GTEST_SKIP() << "MLU device required";
    }
    Device device(/*device_index=*/0);
    device.set_device();
    harness_ = std::make_unique<PleStateHarness>(
        torch::TensorOptions().dtype(torch::kBFloat16).device(device.unwrap()));
  }
  std::unique_ptr<PleStateHarness> harness_;
};

constexpr int64_t kProductionHiddenSize = 2560;
constexpr int64_t kProductionWidth = kStreams * kProductionHiddenSize;
constexpr int64_t kProductionHeadColumns = 640;

Weights make_bangc_weights() {
  Weights weights = make_weights();
  for (const std::string& name : {"key_proj.weight", "value_proj.weight"}) {
    const torch::Tensor compact = weights.at(name).repeat({5, 1});
    torch::Tensor expanded = torch::zeros(
        {compact.size(0), kProductionHiddenSize}, compact.options());
    for (int64_t head = 0; head < kEmbeddingHeads; ++head) {
      expanded
          .slice(/*dim=*/1,
                 head * kProductionHeadColumns,
                 head * kProductionHeadColumns + kShardColumns)
          .copy_(compact.slice(
              /*dim=*/1, head * kShardColumns, (head + 1) * kShardColumns));
    }
    weights.at(name) = std::move(expanded);
  }
  for (const std::string& name :
       {"norm_key.weight", "norm_query.weight", "norm_conv.weight"}) {
    weights.at(name) = weights.at(name).repeat({5});
  }
  weights.at("conv1d.weight") = weights.at("conv1d.weight").repeat({5, 1, 1});
  for (int64_t shard = 0; shard < 2; ++shard) {
    const std::string name = "ple_embedding.ngram_embedding.shard_" +
                             std::to_string(shard) + ".weight";
    torch::Tensor expanded = torch::zeros({kShardRows, kProductionHeadColumns},
                                          weights.at(name).options());
    expanded.slice(/*dim=*/1, /*start=*/0, kShardColumns)
        .copy_(weights.at(name));
    weights.at(name) = std::move(expanded);
  }
  return weights;
}

// Both models own independent physical state and captured buffers. Only the
// candidate adds the outer residual internally; forward() keeps the baseline
// on the Torch/CNNL reference computation even for the supported BangC shapes.
class BangcPleStateHarness final {
 public:
  explicit BangcPleStateHarness(torch::TensorOptions options,
                                bool noncontiguous_hidden = false)
      : options_(std::move(options)),
        weights_(make_bangc_weights()),
        noncontiguous_hidden_(noncontiguous_hidden) {
    ModelArgs args = make_args();
    args.hidden_size(kProductionHiddenSize);
    ModelContext context(ParallelArgs(/*rank=*/0, /*world_size=*/1, nullptr),
                         args,
                         QuantArgs(),
                         options_);
    baseline_ = std::make_unique<Qwen4ExpPLEImpl>(context);
    candidate_ = std::make_unique<Qwen4ExpPLEImpl>(context);
    load_weights();
  }

  torch::Tensor run_step(const Step& step) {
    const int64_t batch = static_cast<int64_t>(step.requests.size());
    const int64_t query = step.query_length;
    ModelInputParams params;
    params.meta.num_sequences = static_cast<int32_t>(batch);
    params.meta.batch_forward_type = BatchForwardType::DECODE;
    params.meta.q_max_seq_len = step.query_length;
    params.meta.num_speculative_tokens = step.query_length - 1;
    params.embedding.linear_state_ids = step.slots;
    params.embedding.linear_state_read_ids = step.read_slots;
    params.attention.host.q_seq_lens.assign(batch, step.query_length);
    for (int64_t request : step.requests) {
      params.attention.host.kv_seq_lens.emplace_back(
          static_cast<int32_t>(lengths_[request] + query));
    }
    const torch::Tensor tokens =
        torch::tensor(step.tokens, torch::kLong).to(options_.device());
    torch::Tensor hidden = ((torch::arange(batch * query * kProductionWidth) +
                             step.hidden_marker * 29)
                                .remainder(97)
                                .to(torch::kFloat32) -
                            48)
                               .div(32)
                               .reshape({batch * query, kProductionWidth})
                               .to(options_);
    if (noncontiguous_hidden_) {
      hidden = hidden.transpose(0, 1).contiguous().transpose(0, 1);
      EXPECT_FALSE(hidden.is_contiguous());
    }
    const int64_t key = (batch << 32) | query;
    if (!baseline_buckets_.contains(key)) {
      baseline_buckets_.emplace(
          key,
          std::make_unique<ReplayBucket>(*baseline_,
                                         params,
                                         tokens,
                                         hidden,
                                         /*add_outer_residual=*/false));
      candidate_buckets_.emplace(
          key,
          std::make_unique<ReplayBucket>(*candidate_,
                                         params,
                                         tokens,
                                         hidden,
                                         /*add_outer_residual=*/true));
    }
    const torch::Tensor reference =
        hidden + baseline_buckets_.at(key)->run(params, tokens, hidden);
    const torch::Tensor actual =
        candidate_buckets_.at(key)->run(params, tokens, hidden);
    EXPECT_EQ(actual.sizes(), reference.sizes());
    EXPECT_EQ(actual.scalar_type(), torch::kBFloat16);
    EXPECT_TRUE(actual.isfinite().all().item<bool>());
    // Fixed before measurement: allow BF16 intermediate rounding in the fused
    // chain, and compare every element rather than only sampled model metrics.
    const torch::Tensor actual_float = actual.to(torch::kCPU, torch::kFloat32);
    const torch::Tensor reference_float =
        reference.to(torch::kCPU, torch::kFloat32);
    EXPECT_TRUE(torch::allclose(actual_float,
                                reference_float,
                                /*rtol=*/0.02,
                                /*atol=*/0.03125))
        << "batch=" << batch << " query=" << query
        << " marker=" << step.hidden_marker << " max_abs_error="
        << (actual_float - reference_float).abs().max().item<float>();
    for (int64_t sequence = 0; sequence < batch; ++sequence) {
      lengths_[step.requests[sequence]] +=
          query > 1 ? step.accepted[sequence] : query;
    }
    return actual;
  }

  void reload_weights() {
    // Old graphs retain prepared tensors. Destroy them before loading changed
    // weights, then create new states and recapture on the next run_step().
    baseline_buckets_.clear();
    candidate_buckets_.clear();
    lengths_.clear();
    weights_.at("value_proj.weight") = weights_.at("value_proj.weight") * 2;
    weights_.at("conv1d.weight") = weights_.at("conv1d.weight") / 2;
    load_weights();
  }

 private:
  void load_weights() {
    baseline_->load_state_dict(StateDict(weights_));
    candidate_->load_state_dict(StateDict(weights_));
    baseline_->verify_loaded_weights("baseline: ");
    candidate_->verify_loaded_weights("candidate: ");
  }

  torch::TensorOptions options_;
  Weights weights_;
  bool noncontiguous_hidden_;
  std::unique_ptr<Qwen4ExpPLEImpl> baseline_;
  std::unique_ptr<Qwen4ExpPLEImpl> candidate_;
  std::unordered_map<int64_t, int64_t> lengths_;
  std::unordered_map<int64_t, std::unique_ptr<ReplayBucket>> baseline_buckets_;
  std::unordered_map<int64_t, std::unique_ptr<ReplayBucket>> candidate_buckets_;
};

class Qwen4ExpPleBangcStateTest : public Qwen4ExpPleStateTest {
 protected:
  void SetUp() override {
    Qwen4ExpPleStateTest::SetUp();
    if (::testing::Test::IsSkipped()) {
      return;
    }
    int32_t clusters = 0;
    int32_t cores = 0;
    ASSERT_EQ(cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, 0),
              cnrtSuccess);
    ASSERT_EQ(cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, 0),
              cnrtSuccess);
    if (clusters < 8 || cores != 4) {
      GTEST_SKIP() << "BangC PLE requires >= 8 clusters and 4 cores/cluster";
    }
  }
};

TEST_F(Qwen4ExpPleStateTest, VerifyReplayRetainsEveryAcceptedPrefixAcrossEos) {
  for (int32_t accepted = 0; accepted <= 4; ++accepted) {
    SCOPED_TRACE("accepted=" + std::to_string(accepted));
    harness_->run_step(
        Step{/*query_length=*/4,
             /*requests=*/{101, 102, 103},
             /*slots=*/{1, 2, 3},
             /*tokens=*/
             {10 + accepted,
              kEos,
              12,
              13,
              20,
              21 + accepted,
              kEos,
              23,
              kEos,
              31,
              32 + accepted,
              33},
             /*accepted=*/{accepted, (accepted + 1) % 5, (accepted + 2) % 5},
             /*read_slots=*/{},
             /*hidden_marker=*/accepted * 2 + 1});
    harness_->run_step(Step{/*query_length=*/1,
                            /*requests=*/{101, 102, 103},
                            /*slots=*/{1, 2, 3},
                            /*tokens=*/{40 + accepted, kEos, 50 + accepted},
                            /*accepted=*/{1, 1, 1},
                            /*read_slots=*/{},
                            /*hidden_marker=*/accepted * 2 + 2});
  }
}

TEST_F(Qwen4ExpPleStateTest, MigratedAndReusedSlotsPreserveOnlyLogicalHistory) {
  harness_->run_step(Step{4,
                          {201, 202, -1},
                          {1, 2, -1},
                          {10, kEos, 12, 13, 20, 21, kEos, 23, 70, 71, 72, 73},
                          {3, 1, 0},
                          {},
                          21});
  harness_->run_step(Step{4,
                          {201, 202, -1},
                          {4, 5, -1},
                          {14, 15, kEos, 17, 24, 25, 26, 27, 74, 75, kEos, 77},
                          {2, 4, 0},
                          {1, 2, -1},
                          22});
  harness_->run_step(
      Step{1, {201, 202, -1}, {4, 5, -1}, {18, 28, 78}, {1, 1, 0}, {}, 23});
  // New request 203 reuses physical slot 4 after request 201 retires. Padding
  // changes sequence ordinal, and request 202 continues in its existing slot.
  harness_->run_step(Step{4,
                          {-1, 203, 202},
                          {-1, 4, 5},
                          {80, 81, 82, 83, kEos, 40, 41, 42, 29, 30, kEos, 32},
                          {0, 1, 2},
                          {},
                          24});
  harness_->run_step(
      Step{1, {202, -1, 203}, {5, -1, 4}, {33, 84, 43}, {1, 0, 1}, {}, 25});
  // Overlapping migration: request 203 writes slot 5 while request 202 reads
  // slot 5 across the same ring checkpoint.
  harness_->run_step(Step{4,
                          {203, 202},
                          {5, 6},
                          {44, 45, 46, 47, 34, 35, 36, 37},
                          {2, 2},
                          {4, 5},
                          26});
  harness_->run_step(Step{1, {203, 202}, {5, 6}, {48, 38}, {1, 1}, {}, 27});
}

TEST_F(Qwen4ExpPleStateTest, RequestStateSurvivesBatchAndQueryBucketChanges) {
  harness_->run_step(Step{4, {301}, {1}, {10, kEos, 12, 13}, {1}, {}, 31});
  harness_->run_step(Step{4,
                          {301, 302, -1},
                          {1, 2, -1},
                          {14, 15, 16, 17, 20, 21, kEos, 23, 90, 91, 92, 93},
                          {3, 2, 0},
                          {},
                          32});
  harness_->run_step(Step{1, {302}, {2}, {24}, {1}, {}, 33});
  harness_->run_step(
      Step{1, {301, -1, 302}, {1, -1, 2}, {18, kEos, 25}, {1, 0, 1}, {}, 34});
  harness_->run_step(Step{4, {302}, {2}, {26, 27, kEos, 29}, {2}, {}, 35});
  harness_->run_step(Step{1, {302}, {2}, {30}, {1}, {}, 36});
}

TEST_F(Qwen4ExpPleStateTest,
       TorchFallbackOuterResidualRetainsStateAcrossVerifyReplay) {
  PleStateHarness harness(
      torch::TensorOptions()
          .dtype(torch::kBFloat16)
          .device(torch::Device(torch::kPrivateUse1, /*index=*/0)),
      /*add_outer_residual=*/true);
  for (int32_t accepted = 0; accepted <= 4; ++accepted) {
    SCOPED_TRACE(accepted);
    harness.run_step(Step{
        4, {401}, {1}, {10, kEos, 12, 13}, {accepted}, {}, 51 + accepted * 2});
    harness.run_step(
        Step{1, {401}, {1}, {20 + accepted}, {1}, {}, 52 + accepted * 2});
  }
  harness.run_step(Step{4,
                        {401, 402},
                        {3, 4},
                        {30, 31, kEos, 33, 40, 41, 42, 43},
                        {2, 1},
                        {1, -1},
                        65});
  harness.run_step(Step{1, {402, 401}, {4, 3}, {44, 34}, {1, 1}, {}, 66});
}

TEST_F(Qwen4ExpPleStateTest, TorchFallbackRetainsProductionWidthReplayState) {
  const auto options =
      torch::TensorOptions()
          .dtype(torch::kBFloat16)
          .device(torch::Device(torch::kPrivateUse1, /*index=*/0));
  for (const bool shared_gamma : {false, true}) {
    SCOPED_TRACE(shared_gamma);
    ModelArgs args = make_args();
    args.hidden_size(2560);
    Weights weights = make_weights();
    weights.at("key_proj.weight") =
        weights.at("key_proj.weight").repeat({5, 1});
    weights.at("value_proj.weight") =
        weights.at("value_proj.weight").repeat({5, 1});
    for (const std::string& name :
         {"norm_key.weight", "norm_query.weight", "norm_conv.weight"}) {
      weights.at(name) = weights.at(name).repeat({5});
    }
    weights.at("conv1d.weight") = weights.at("conv1d.weight").repeat({5, 1, 1});
    if (shared_gamma) {
      for (const std::string& name :
           {"norm_key.weight", "norm_query.weight", "norm_conv.weight"}) {
        weights.at(name) = weights.at(name)
                               .slice(/*dim=*/0, /*start=*/0, /*end=*/2560)
                               .clone();
      }
    }

    ModelContext context(ParallelArgs(/*rank=*/0, /*world_size=*/1, nullptr),
                         args,
                         QuantArgs(),
                         options);
    Qwen4ExpPLEImpl baseline(context);
    Qwen4ExpPLEImpl candidate(context);
    baseline.load_state_dict(StateDict(weights));
    candidate.load_state_dict(StateDict(weights));
    std::unordered_map<int64_t, std::unique_ptr<ReplayBucket>> baseline_buckets;
    std::unordered_map<int64_t, std::unique_ptr<ReplayBucket>>
        candidate_buckets;
    int64_t committed = 0;
    for (int64_t round = 0; round < 12; ++round) {
      const int32_t query = round % 2 == 0 ? 4 : 1;
      const int64_t batch = round < 10 ? 1 : 2;
      ModelInputParams params;
      params.meta.num_sequences = static_cast<int32_t>(batch);
      params.meta.batch_forward_type = BatchForwardType::DECODE;
      params.meta.q_max_seq_len = query;
      params.meta.num_speculative_tokens = query - 1;
      params.embedding.linear_state_ids =
          batch == 1 ? std::vector<int32_t>{1} : std::vector<int32_t>{3, 4};
      params.embedding.linear_state_read_ids =
          round == 10 ? std::vector<int32_t>{1, -1} : std::vector<int32_t>{};
      params.attention.host.q_seq_lens.assign(batch, query);
      params.attention.host.kv_seq_lens.assign(
          batch, static_cast<int32_t>(committed + query));
      if (batch == 2) {
        params.attention.host.kv_seq_lens[1] = round == 10 ? query : 3;
      }
      const torch::Tensor tokens =
          (torch::arange(batch * query, torch::kLong) + 10 + round)
              .to(options.device());
      const torch::Tensor hidden = ((torch::arange(batch * query * 10240)
                                         .remainder(97)
                                         .to(torch::kFloat32) -
                                     48 + round)
                                        .div(32)
                                        .reshape({batch * query, 10240}))
                                       .to(options);
      const int64_t key = batch * 8 + query;
      if (!baseline_buckets.contains(key)) {
        baseline_buckets.emplace(
            key,
            std::make_unique<ReplayBucket>(baseline,
                                           params,
                                           tokens,
                                           hidden,
                                           /*add_outer_residual=*/false));
        candidate_buckets.emplace(
            key,
            std::make_unique<ReplayBucket>(candidate,
                                           params,
                                           tokens,
                                           hidden,
                                           /*add_outer_residual=*/true));
      }
      const torch::Tensor expected =
          hidden + baseline_buckets.at(key)->run(params, tokens, hidden);
      const torch::Tensor actual =
          candidate_buckets.at(key)->run(params, tokens, hidden);
      if (shared_gamma) {
        ASSERT_TRUE(equal_bytes(actual, expected)) << "round=" << round;
      } else {
        ASSERT_TRUE(actual.isfinite().all().item<bool>());
        ASSERT_TRUE(torch::allclose(model_metrics(actual),
                                    model_metrics(expected),
                                    /*rtol=*/1e-3,
                                    /*atol=*/1e-3))
            << "round=" << round;
      }
      committed += query == 4 ? round / 2 % 5 : 1;
    }
  }
}

TEST_F(Qwen4ExpPleBangcStateTest,
       NoncontiguousFallbackPreservesHistoryAcrossReplay) {
  BangcPleStateHarness harness(
      torch::TensorOptions()
          .dtype(torch::kBFloat16)
          .device(torch::Device(torch::kPrivateUse1, /*index=*/0)),
      /*noncontiguous_hidden=*/true);
  for (int32_t accepted = 0; accepted <= 4; ++accepted) {
    harness.run_step(Step{4,
                          {901, 902},
                          {1, 2},
                          {10, kEos, 12, 13, 20, 21, kEos, 23},
                          {accepted, accepted},
                          {},
                          201 + accepted * 2});
    harness.run_step(Step{1,
                          {902, 901},
                          {2, 1},
                          {24 + accepted, 14 + accepted},
                          {1, 1},
                          {},
                          202 + accepted * 2});
  }
}

TEST_F(Qwen4ExpPleBangcStateTest,
       FullWidthReplayPreservesAcceptedPrefixesAcrossPathAndSlotChanges) {
  BangcPleStateHarness harness(
      torch::TensorOptions()
          .dtype(torch::kBFloat16)
          .device(torch::Device(torch::kPrivateUse1, /*index=*/0)));
  // E=2560, K=10240, V=2560, and Q4/B1 or B2 satisfy the
  // prepared BangC dispatch. Q1 and B3 exercise the general BangC path.
  torch::Tensor previous;
  for (int32_t accepted = 0; accepted <= 4; ++accepted) {
    SCOPED_TRACE("B1 accepted=" + std::to_string(accepted));
    const torch::Tensor actual =
        harness.run_step(Step{4,
                              {801},
                              {1},
                              {10 + accepted, kEos, 12 + accepted, 13},
                              {accepted},
                              {},
                              101 + accepted * 2});
    if (previous.defined()) {
      EXPECT_FALSE(equal_bytes(actual, previous));
    }
    previous = actual;
    harness.run_step(
        Step{1, {801}, {1}, {20 + accepted}, {1}, {}, 102 + accepted * 2});
  }
  // Migrate the continuing request and introduce a second independent state.
  harness.run_step(Step{4,
                        {801, 802},
                        {3, 4},
                        {30, 31, kEos, 33, kEos, 40, 41, 42},
                        {2, 1},
                        {1, -1},
                        120});
  for (int32_t accepted = 0; accepted <= 4; ++accepted) {
    SCOPED_TRACE("B2 accepted=" + std::to_string(accepted));
    harness.run_step(
        Step{4,
             {801, 802},
             {3, 4},
             {50 + accepted, kEos, 52, 53, 60, 61 + accepted, kEos, 63},
             {accepted, 4 - accepted},
             {},
             121 + accepted});
  }
  // Reorder and migrate both live requests across prepared and general paths.
  harness.run_step(Step{1,
                        {802, 801, 803},
                        {6, 7, 8},
                        {70, kEos, 80},
                        {1, 1, 1},
                        {4, 3, -1},
                        130});
  harness.run_step(Step{4,
                        {802, 801, 803},
                        {6, 7, 8},
                        {71, 72, kEos, 74, 81, 82, 83, 84, kEos, 90, 91, 92},
                        {0, 4, 2},
                        {},
                        131});
  harness.run_step(
      Step{1, {802, 801, 803}, {6, 7, 8}, {75, 85, 93}, {1, 1, 1}, {}, 132});
  harness.run_step(Step{4, {801}, {9}, {86, kEos, 88, 89}, {4}, {7}, 133});
  harness.run_step(Step{1, {801}, {9}, {90}, {1}, {}, 134});
}

TEST_F(Qwen4ExpPleBangcStateTest,
       ChangedWeightsUseNewPreparedStateAfterGraphRecapture) {
  BangcPleStateHarness harness(
      torch::TensorOptions()
          .dtype(torch::kBFloat16)
          .device(torch::Device(torch::kPrivateUse1, /*index=*/0)));
  const Step first{4, {901}, {1}, {10, kEos, 12, 13}, {4}, {}, 201};
  const torch::Tensor before = harness.run_step(first);
  harness.reload_weights();
  const torch::Tensor after = harness.run_step(first);
  EXPECT_FALSE(equal_bytes(before, after));
  harness.run_step(Step{4,
                        {901, 902},
                        {3, 4},
                        {20, 21, kEos, 23, kEos, 30, 31, 32},
                        {1, 3},
                        {1, -1},
                        202});
  harness.run_step(Step{1, {902, 901}, {4, 3}, {33, 24}, {1, 1}, {}, 203});
}

TEST_F(Qwen4ExpPleBangcStateTest,
       GeneralReplayRetainsVariableWidthAcceptedPrefixes) {
  BangcPleStateHarness harness(
      torch::TensorOptions()
          .dtype(torch::kBFloat16)
          .device(torch::Device(torch::kPrivateUse1, /*index=*/0)));
  int64_t marker = 300;
  for (int32_t query : {6, 8, 17}) {
    for (int32_t accepted = 0; accepted <= query; ++accepted) {
      SCOPED_TRACE("query=" + std::to_string(query) +
                   " accepted=" + std::to_string(accepted));
      std::vector<int64_t> tokens(query, 11 + accepted);
      tokens[query / 2] = kEos;
      harness.run_step(
          Step{query, {1001}, {1}, tokens, {accepted}, {}, marker++});
      harness.run_step(
          Step{1, {1001}, {1}, {31 + accepted}, {1}, {}, marker++});
    }
  }
}

TEST_F(Qwen4ExpPleBangcStateTest,
       GeneralMixedLengthPrefillKeepsIndependentRequestHistories) {
  const torch::TensorOptions options =
      torch::TensorOptions()
          .dtype(torch::kBFloat16)
          .device(torch::Device(torch::kPrivateUse1, /*index=*/0));
  ModelArgs args = make_args();
  args.hidden_size(kProductionHiddenSize);
  ModelContext context(ParallelArgs(/*rank=*/0, /*world_size=*/1, nullptr),
                       args,
                       QuantArgs(),
                       options);
  Qwen4ExpPLEImpl first(context);
  Qwen4ExpPLEImpl second(context);
  Qwen4ExpPLEImpl candidate(context);
  const Weights weights = make_bangc_weights();
  first.load_state_dict(StateDict(weights));
  second.load_state_dict(StateDict(weights));
  candidate.load_state_dict(StateDict(weights));
  std::vector<int32_t> totals(2, 0);
  int64_t marker = 0;
  for (const std::vector<int32_t>& lengths :
       {std::vector<int32_t>{3, 7}, {8, 2}, {1, 1}, {17, 13}}) {
    ModelInputParams params;
    params.meta.num_sequences = 2;
    params.meta.batch_forward_type = BatchForwardType::PREFILL;
    params.embedding.linear_state_ids = {1, 2};
    params.attention.host.q_seq_lens = lengths;
    for (size_t request = 0; request < totals.size(); ++request) {
      totals[request] += lengths[request];
    }
    params.attention.host.kv_seq_lens = totals;
    const int64_t count = lengths[0] + lengths[1];
    const torch::Tensor tokens = (torch::arange(count, torch::kLong) + marker)
                                     .remainder(29)
                                     .to(options.device());
    const torch::Tensor hidden =
        ((torch::arange(count * kProductionWidth, torch::kFloat32) + marker)
             .remainder(97) -
         48)
            .div(32)
            .reshape({count, kProductionWidth})
            .to(options);
    const auto run = [](Qwen4ExpPLEImpl& model,
                        const ModelInputParams& params,
                        const torch::Tensor& hidden,
                        const torch::Tensor& tokens,
                        bool residual) {
      auto state = model.create_ple_decode_state(params, tokens.numel());
      model.prepare_ple_decode(*state, params);
      model.prefetch_ple_decode(*state, tokens);
      KVCache cache;
      torch::Tensor output =
          residual ? model.forward_with_residual(
                         hidden, tokens, cache, params, state.get())
                   : model.forward(hidden, tokens, cache, params, state.get());
      model.finish_ple_decode(*state);
      return output;
    };
    std::vector<torch::Tensor> expected;
    expected.reserve(lengths.size());
    int64_t offset = 0;
    for (size_t i = 0; i < lengths.size(); ++i) {
      auto single = params;
      single.meta.num_sequences = 1;
      single.embedding.linear_state_ids = {1};
      single.attention.host.q_seq_lens = {lengths[i]};
      single.attention.host.kv_seq_lens = {totals[i]};
      expected.emplace_back(run(i == 0 ? first : second,
                                single,
                                hidden.narrow(0, offset, lengths[i]),
                                tokens.narrow(0, offset, lengths[i]),
                                false));
      offset += lengths[i];
    }
    const auto reference =
        (hidden + torch::cat(expected)).cpu().to(torch::kFloat32);
    const auto actual =
        run(candidate, params, hidden, tokens, true).cpu().to(torch::kFloat32);
    EXPECT_TRUE(
        torch::allclose(actual, reference, /*rtol=*/0.02, /*atol=*/0.03125))
        << "chunk=" << marker
        << " max_abs_error=" << (actual - reference).abs().max().item<float>();
    ++marker;
  }
}

}  // namespace
}  // namespace xllm::layer
