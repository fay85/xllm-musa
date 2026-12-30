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
#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "core/framework/parallel_state/process_group.h"
#include "core/platform/platform.h"
#include "models/llm/qwen3_next_hybrid_base.h"
#include "models/model_registry.h"
namespace xllm {
namespace {
TEST(LinearAttentionPolicyTest, BackendConstraintAppliesBeyondGlmNext) {
  ModelArgs args;
  args.layer_types(/*layer_types=*/{"linear_attention"});
  for (const std::string& model_type :
       {"glm5_next", "qwen3_5", "qwen3_next", "unregistered_linear_model"}) {
    const LinearAttentionPolicy policy =
        ModelRegistry::get_linear_attention_policy(model_type);
    EXPECT_EQ(validate_linear_attention_kv_split(
                  args, policy, /*effective_kv_split_size=*/2)
                  .has_value(),
              Platform::is_mlu())
        << model_type;
  }
}

TEST(LinearAttentionPolicyTest, OnlyMluGlmNextRegistersCpHeadSharding) {
  const LinearAttentionPolicy policy =
      ModelRegistry::get_linear_attention_policy("glm5_next");
  EXPECT_EQ(linear_head_tp_size(policy, /*attention_tp_size=*/2, /*cp_size=*/4),
            Platform::is_mlu() ? 8 : 2);
  for (const std::string& model_type :
       {"qwen3_5", "glm5_next_mtp", "unregistered_linear_model"}) {
    const LinearAttentionPolicy other_policy =
        ModelRegistry::get_linear_attention_policy(model_type);
    EXPECT_EQ(linear_head_tp_size(
                  other_policy, /*attention_tp_size=*/2, /*cp_size=*/4),
              2)
        << model_type;
  }
}

TEST(LinearAttentionPolicyTest, ModelRegistrationKeepsBackendConstraint) {
  const std::string model_type = "linear_head_sharding_fixture";
  ModelRegistry::register_linear_head_sharding(model_type,
                                               LinearHeadSharding::CP_TP);
  const LinearAttentionPolicy policy =
      ModelRegistry::get_linear_attention_policy(model_type);
  EXPECT_EQ(linear_head_tp_size(policy, /*attention_tp_size=*/2, /*cp_size=*/4),
            8);
  EXPECT_EQ(policy.requires_unsplit_kv, Platform::is_mlu());
  EXPECT_FALSE(policy.replicate_kv_heads_across_dcp);
  for (const auto* name : {"qwen4_moe", "qwen4_moe_text", "qwen4_moe_mtp"}) {
    EXPECT_EQ(ModelRegistry::get_linear_attention_policy(name)
                  .replicate_kv_heads_across_dcp,
              Platform::is_musa())
        << name;
  }

  const LinearAttentionPolicy unknown_policy =
      ModelRegistry::get_linear_attention_policy("other_linear_model");
  EXPECT_EQ(linear_head_tp_size(
                unknown_policy, /*attention_tp_size=*/2, /*cp_size=*/4),
            2);
}

TEST(Qwen3HybridSharingTest, ReplacesRegisteredVocabularyModules) {
  torch::NoGradGuard no_grad;
  ProcessGroup group(/*rank=*/0, /*world_size=*/1, torch::kCPU);
  ParallelArgs parallel(/*rank=*/0, /*world_size=*/1, &group);
  parallel.tp_group_ = &group;
  parallel.lm_head_group_ = &group;
  ModelArgs args;
  args.model_type(/*model_type=*/"qwen3_5_text")
      .n_layers(/*n_layers=*/0)
      .hidden_size(/*hidden_size=*/8)
      .vocab_size(/*vocab_size=*/8)
      .rms_norm_eps(/*rms_norm_eps=*/1e-6);
  const torch::TensorOptions options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
#if defined(USE_NPU)
  // The 4-arg ctor runs aclrtSetDevice/atb setup on the given device and
  // crashes on a CPU device (index -1). The 5-arg overload stores members
  // only (py_causal_lm_test precedent), keeping the harness platform-neutral.
  const ModelContext context(
      parallel, args, QuantArgs(), options, /*context=*/nullptr);
#else
  const ModelContext context(parallel, args, QuantArgs(), options);
#endif
  auto target_model = std::make_shared<Qwen3HybridModelImplBase>(context);
  Qwen3HybridForCausalLMImplBase target(context);
  target.set_model_module(target_model);
  auto draft_model = std::make_shared<Qwen3HybridModelImplBase>(context);
  Qwen3HybridForCausalLMImplBase draft(context);
  draft.set_model_module(draft_model);
  auto embedding = target.get_word_embedding();
  auto head = target.get_lm_head();
  embedding->weight().copy_(torch::arange(/*end=*/64, options).reshape({8, 8}));
  head->weight().copy_(torch::arange(/*end=*/64, options).reshape({8, 8}) + 1);
  const torch::Tensor embedding_weights = embedding->weight().clone();
  const torch::Tensor head_weights = head->weight().clone();
  const torch::Tensor tokens = torch::tensor({1, 3}, torch::kInt64);
  const torch::Tensor hidden =
      torch::arange(/*end=*/16, options).reshape({2, 8});
  const torch::Tensor expected_embedding = embedding->forward(tokens).clone();
  const torch::Tensor expected_logits = head->forward(hidden).clone();
  const std::weak_ptr<layer::WordEmbeddingImpl> old_embedding =
      draft.get_word_embedding().ptr();
  const std::weak_ptr<layer::ColumnParallelLinearImpl> old_head =
      draft.get_lm_head().ptr();
  ASSERT_FALSE(old_embedding.expired());
  ASSERT_FALSE(old_head.expired());
  draft.set_word_embedding(embedding);
  draft.set_lm_head(head);
  EXPECT_TRUE(old_embedding.expired());
  EXPECT_TRUE(old_head.expired());
  EXPECT_EQ(draft.get_word_embedding().ptr(), embedding.ptr());
  EXPECT_EQ(draft.get_lm_head().ptr(), head.ptr());
  EXPECT_EQ(draft_model->named_children()["embed_tokens"], embedding.ptr());
  EXPECT_EQ(draft.named_children()["lm_head"], head.ptr());
  EXPECT_TRUE(draft.named_parameters()["model.embed_tokens.weight"].is_same(
      embedding->weight()));
  EXPECT_TRUE(
      draft.named_parameters()["lm_head.weight"].is_same(head->weight()));
  draft.set_word_embedding(embedding);
  draft.set_lm_head(head);
  EXPECT_EQ(draft_model->named_children().size(), 3);
  EXPECT_EQ(draft.named_children().size(), 2);
  EXPECT_TRUE(torch::equal(embedding->weight(), embedding_weights));
  EXPECT_TRUE(torch::equal(head->weight(), head_weights));
  EXPECT_TRUE(torch::equal(draft.get_word_embedding()->forward(tokens),
                           expected_embedding));
  EXPECT_TRUE(
      torch::equal(draft.get_lm_head()->forward(hidden), expected_logits));
}
}  // namespace
}  // namespace xllm
