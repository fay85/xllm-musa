/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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
#if defined(USE_MUSA)
#include <ATen/Context.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch_musa/csrc/core/MUSAHooksInterface.h>

#include <mutex>

#include "core/framework/model/musa_pinned_staging.h"
#endif

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/common/global_flags.h"
#include "core/framework/batch/batch.h"
#include "core/framework/block/block_manager_impl.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/constraint/json_object_grammar.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/request/stopping_checker.h"
#include "core/runtime/forward_params.h"
#include "core/runtime/forward_shared_memory_manager.h"

namespace xllm {

#if defined(USE_NPU)
TEST(BatchPackedInputTest,
     DeferredSharedMemoryMaterializationReusesPinnedPayload) {
  ASSERT_TRUE(ExecutionConfig::get_instance().use_contiguous_input_buffer());
  const torch::Device device(torch::kPrivateUse1, 0);
  ForwardInput input;
  input.token_ids = torch::tensor({1, 2, 3}, torch::kInt32);
  input.positions = torch::tensor({0, 1, 2}, torch::kInt32);

  const std::string name = ForwardSharedMemoryManager::create_unique_name(
      "batch_test_deferred_pinned_payload",
      /*dp_group=*/0,
      ForwardType::RAW_INPUT,
      /*rank=*/0);
  bool is_creator = false;
  ForwardSharedMemoryManager writer(
      name, /*size=*/1 << 20, is_creator, ForwardType::RAW_INPUT);
  bool is_reader_creator = false;
  ForwardSharedMemoryManager reader(
      name, /*size=*/1 << 20, is_reader_creator, ForwardType::RAW_INPUT);
  ASSERT_TRUE(writer.input_write(input));

  ForwardInput deferred_input;
  reader.input_read(deferred_input,
                    device,
                    InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE);
  ASSERT_TRUE(deferred_input.runtime_.input_host_buffer.is_pinned());
  ASSERT_FALSE(deferred_input.runtime_.device_tensors_ready);
  const void* payload = deferred_input.runtime_.input_host_buffer.data_ptr();
  input.token_ids.fill_(9);
  ASSERT_TRUE(writer.input_write(input));

  const ForwardInput materialized_input =
      deferred_input.to(device, torch::kFloat32);
  EXPECT_EQ(materialized_input.runtime_.input_host_buffer.data_ptr(), payload);
  EXPECT_TRUE(materialized_input.runtime_.input_host_buffer.is_pinned());
  EXPECT_TRUE(materialized_input.runtime_.device_tensors_ready);
  EXPECT_EQ(materialized_input.runtime_.device_input_buffer.device(), device);
  deferred_input = ForwardInput();
  EXPECT_TRUE(torch::equal(materialized_input.token_ids.cpu(),
                           torch::tensor({1, 2, 3}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(materialized_input.token_ids_host,
                           torch::tensor({1, 2, 3}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(materialized_input.positions.cpu(),
                           torch::tensor({0, 1, 2}, torch::kInt32)));
}

TEST(BatchPackedInputTest, MaterializationPinsPageablePackedPayload) {
  ASSERT_TRUE(ExecutionConfig::get_instance().use_contiguous_input_buffer());
  const torch::Device device(torch::kPrivateUse1, 0);
  ForwardInput input;
  input.token_ids = torch::tensor({4, 5}, torch::kInt32);
  input.positions = torch::tensor({0, 1}, torch::kInt32);
  proto::PackedForwardInput packed_input;
  ASSERT_TRUE(forward_input_to_packed_proto(input, &packed_input));

  ForwardInput lazy_input;
  packed_proto_to_forward_input(packed_input, lazy_input, device, nullptr);
  lazy_input.runtime_.input_host_buffer =
      lazy_input.runtime_.input_host_buffer.clone();
  ASSERT_FALSE(lazy_input.runtime_.input_host_buffer.is_pinned());

  const ForwardInput materialized_input =
      lazy_input.to(device, torch::kFloat32);
  EXPECT_NE(materialized_input.runtime_.input_host_buffer.data_ptr(),
            lazy_input.runtime_.input_host_buffer.data_ptr());
  EXPECT_TRUE(materialized_input.runtime_.input_host_buffer.is_pinned());
  EXPECT_TRUE(torch::equal(materialized_input.runtime_.input_host_buffer,
                           lazy_input.runtime_.input_host_buffer));
  lazy_input = ForwardInput();
  EXPECT_TRUE(
      torch::equal(materialized_input.token_ids.cpu(), input.token_ids));
  EXPECT_TRUE(
      torch::equal(materialized_input.positions.cpu(), input.positions));
}
#endif

namespace {

class PackedDecodeInput final {
 public:
  PackedDecodeInput() : manager_(make_options()) {
    sampling_param_.logprobs = true;
    stopping_checker_.set_max_generated_tokens(4);
  }

  ForwardInput make_decode_input(int32_t num_sequences = 1) {
    SequenceParams params;
    params.seq_capacity = 32;
    params.sampling_param = &sampling_param_;
    params.stopping_checker = &stopping_checker_;
    params.enable_schedule_overlap = true;
    Batch batch;
    for (int32_t row = 0; row < num_sequences; ++row) {
      const int32_t first_token = row * 4 + 1;
      sequences_.emplace_back(std::make_unique<Sequence>(
          row,
          std::vector<int32_t>{first_token, first_token + 1, first_token + 2},
          torch::Tensor(),
          MMData(),
          IncrementalDecoder("", 3, false, false),
          params));
      Sequence* sequence = sequences_.back().get();
      sequence->kv_state().add_blocks(BlockType::KV, manager_.allocate(1));
      sequence->kv_state().set_kv_cache_tokens_num(3);
      sequence->append_token(first_token + 3);
      batch.add(sequence, 1);
    }
    return batch.prepare_forward_input(1, 0, ModelArgs());
  }

 private:
  static BlockManager::Options make_options() {
    BlockManager::Options options;
    options.num_blocks(8).kv_block_size(4);
    return options;
  }

  RequestSamplingParam sampling_param_;
  StoppingChecker stopping_checker_;
  BlockManagerImpl manager_;
  std::vector<std::unique_ptr<Sequence>> sequences_;
};

template <typename T>
bool tensor_equals_vector(const torch::Tensor& tensor,
                          const std::vector<T>& values) {
  auto flat = tensor.flatten();
  if (flat.size(0) != values.size()) {
    return false;
  }
  for (int64_t i = 0; i < flat.size(0); ++i) {
    if (flat[i].item<T>() != values[static_cast<size_t>(i)]) {
      return false;
    }
  }
  return true;
}

}  // namespace

TEST(BatchPackedInputTest, ModelInputConversionExpandsMixedAdapterIds) {
  ModelInputParams input_params;
  input_params.adapter_ids = {7, 0, 11};
#if defined(USE_NPU)
  input_params.attention.host.q_seq_lens = {2, 1, 3};
#else
  input_params.attention.host.q_seq_lens = {0, 2, 3, 6};
#endif
  const ModelInputParams converted =
      input_params.to(torch::Device(torch::kCPU));
  ASSERT_TRUE(converted.adapter_ids_per_token.defined());
  EXPECT_TRUE(tensor_equals_vector<int64_t>(converted.adapter_ids_per_token,
                                            {7, 7, 0, 11, 11, 11}));
}

TEST(BatchPackedInputTest, PackedProtoLazyUnpackPreservesLinearReadWriteIds) {
  PackedDecodeInput fixture;
  ForwardInput input = fixture.make_decode_input(/*num_sequences=*/2);
  ASSERT_EQ(input.input_params.meta.num_sequences, 2);
  input.input_params.embedding.engram_lookback_token_ids = {24, 23, 34, 33};
  input.input_params.embedding.linear_state_ids = {7, 8};
  input.input_params.embedding.linear_state_indices =
      torch::tensor({7, 8}, torch::kInt32);
  input.input_params.embedding.linear_state_read_ids = {3, 4};
  input.input_params.embedding.linear_state_read_indices =
      torch::tensor({3, 4}, torch::kInt32);

  proto::PackedForwardInput packed_input;
  ASSERT_TRUE(forward_input_to_packed_proto(input, &packed_input));

  ForwardInput lazy_input;
  packed_proto_to_forward_input(
      packed_input, lazy_input, torch::Device(torch::kCPU), nullptr);
  EXPECT_TRUE(lazy_input.input_params.embedding.linear_state_read_ids.empty());
  EXPECT_TRUE(lazy_input.runtime_.input_host_buffer_has_layout);

  ForwardInput unpacked_input;
  unpacked_input.input_params.dit_forward_input.emplace().batch_size = 1;
  ASSERT_TRUE(detail::unpack_from_input_host_buffer(lazy_input,
                                                    torch::Device(torch::kCPU),
                                                    torch::kFloat32,
                                                    unpacked_input,
                                                    false));
  EXPECT_EQ(unpacked_input.input_params.embedding.engram_lookback_token_ids,
            (std::vector<int32_t>{24, 23, 34, 33}));
  EXPECT_FALSE(unpacked_input.input_params.dit_forward_input.has_value());
  EXPECT_EQ(unpacked_input.input_params.embedding.linear_state_ids,
            std::vector<int32_t>({7, 8}));
  EXPECT_EQ(unpacked_input.input_params.embedding.linear_state_read_ids,
            std::vector<int32_t>({3, 4}));
  EXPECT_FALSE(unpacked_input.input_params.embedding.linear_state_read_indices
                   .defined());
  ModelInputParams device_params =
      unpacked_input.input_params.to(torch::Device(torch::kCPU));
  EXPECT_EQ(device_params.embedding.engram_lookback_token_ids,
            (std::vector<int32_t>{24, 23, 34, 33}));
  EXPECT_TRUE(torch::equal(device_params.embedding.linear_state_read_indices,
                           torch::tensor({3, 4}, torch::kInt32)));
}

TEST(BatchPackedInputTest,
     LinearReadIndicesPreserveHostIdsAndClearWithTargetState) {
  ModelInputParams params;
  params.meta.num_sequences = 2;
  params.linear_state_validity_mask = {0, 1};
  params.linear_state_validity_mask_tensor =
      torch::tensor({0, 1}, torch::kInt32);
  params.embedding.linear_state_ids = {7, 8};
  params.embedding.linear_state_read_ids = {3, 4};
  ModelInputParams device_params = params.to(torch::Device(torch::kCPU));
  EXPECT_EQ(device_params.embedding.linear_state_read_ids,
            std::vector<int32_t>({3, 4}));
  EXPECT_TRUE(torch::equal(device_params.embedding.linear_state_read_indices,
                           torch::tensor({3, 4}, torch::kInt32)));
  EXPECT_EQ(device_params.linear_state_validity_mask,
            (std::vector<int64_t>{0, 1}));
  EXPECT_TRUE(torch::equal(device_params.linear_state_validity_mask_tensor,
                           torch::tensor({0, 1}, torch::kInt32)));
  device_params.clear_linear_attention_state();
  EXPECT_TRUE(device_params.linear_state_validity_mask.empty());
  EXPECT_FALSE(device_params.linear_state_validity_mask_tensor.defined());
  EXPECT_TRUE(device_params.embedding.linear_state_ids.empty());
  EXPECT_TRUE(device_params.embedding.linear_state_read_ids.empty());
  EXPECT_FALSE(device_params.embedding.linear_state_indices.defined());
  EXPECT_FALSE(device_params.embedding.linear_state_read_indices.defined());
}

TEST(BatchPackedInputTest, PackedProtoLazyUnpackRestoresSampleIdxes) {
  PackedDecodeInput fixture;
  ForwardInput input = fixture.make_decode_input(/*num_sequences=*/1);
  ASSERT_TRUE(input.sampling_params.sample_idxes.defined());
  input.sampling_params.filter_bitmask =
      torch::tensor({{static_cast<int32_t>(0x5)}},
                    torch::TensorOptions().dtype(torch::kInt32));

  proto::PackedForwardInput packed_input;
  ASSERT_TRUE(forward_input_to_packed_proto(input, &packed_input));

  ForwardInput lazy_input;
  packed_proto_to_forward_input(
      packed_input, lazy_input, torch::Device(torch::kCPU), nullptr);
  EXPECT_FALSE(lazy_input.sampling_params.sample_idxes.defined());
  EXPECT_TRUE(lazy_input.runtime_.input_host_buffer_has_layout);

  ForwardInput unpacked_input;
  ASSERT_TRUE(detail::unpack_from_input_host_buffer(lazy_input,
                                                    torch::Device(torch::kCPU),
                                                    torch::kFloat32,
                                                    unpacked_input,
                                                    false));
  ASSERT_TRUE(unpacked_input.sampling_params.sample_idxes.defined());
  EXPECT_TRUE(tensor_equals_vector<int32_t>(
      unpacked_input.sampling_params.sample_idxes, {0}));
  ASSERT_TRUE(unpacked_input.sampling_params.filter_bitmask.defined());
  EXPECT_TRUE(torch::equal(unpacked_input.sampling_params.filter_bitmask,
                           input.sampling_params.filter_bitmask));
}

TEST(BatchPackedInputTest, PackedProtoPreservesDiTGenerationParams) {
  ForwardInput input;
  DiTForwardInput& dit_input = input.input_params.dit_forward_input.emplace();
  dit_input.batch_size = 1;
  dit_input.media_sources.add(
      "prompt_video",
      "video",
      torch::tensor({1, 2}, torch::dtype(torch::kUInt8)),
      {{std::string("prompt_video_fps"), 24.0}});
  dit_input.media_sources.add(
      "image", "image", torch::tensor({3, 4}, torch::dtype(torch::kUInt8)));
  dit_input.media_sources.add(
      "mask_image",
      "image",
      torch::tensor({5, 6}, torch::dtype(torch::kUInt8)));
  dit_input.tensor_sources.add(
      "prompt_embed",
      torch::tensor({1.5f, 2.5f}),
      {{std::string("prompt_token_tags"), std::vector<int64_t>{0, 1}}});
  dit_input.tensor_sources.add("latent", torch::tensor({3.5f, 4.5f}));
  DiTGenerationParams& params = dit_input.generation_params;
  params.width = 640;
  params.height = 480;
  params.num_inference_steps = 31;
  params.true_cfg_scale = 2.5f;
  params.guidance_scale = 6.5f;
  params.num_images_per_prompt = 2;
  params.num_videos_per_prompt = 3;
  params.seed = 1234567;
  params.seed_is_set = true;
  params.max_sequence_length = 768;
  params.strength = 0.75f;
  params.enable_cfg_renorm = false;
  params.cfg_renorm_min = 0.25f;
  params.audio_duration_frames = 321;
  params.audio_steps = 24;
  params.audio_guidance_method = "apg";
  params.audio_sampling_rate = 48000;
  params.num_frames = 49;
  params.video_fps = 12.5;
  params.guidance_scale_2 = 4.25f;
  params.seconds = 7;
  params.boundary_ratio = 0.8f;
  params.flow_shift = 1.25f;
  params.max_new_tokens = 96;
  params.diffusion_steps = 12;
  params.temperature = 0.6f;
  params.top_k = 32;
  params.top_p = 0.85f;
  params.repetition_penalty = 1.2f;

  proto::PackedForwardInput packed_input;
  ASSERT_TRUE(forward_input_to_packed_proto(input, &packed_input));

  ForwardInput lazy_input;
  packed_proto_to_forward_input(
      packed_input, lazy_input, torch::Device(torch::kCPU), nullptr);
  ForwardInput unpacked_input;
  ASSERT_TRUE(detail::unpack_from_input_host_buffer(lazy_input,
                                                    torch::Device(torch::kCPU),
                                                    torch::kFloat32,
                                                    unpacked_input,
                                                    false));

  ASSERT_TRUE(unpacked_input.input_params.dit_forward_input.has_value());
  const DiTForwardInput& unpacked_dit_input =
      *unpacked_input.input_params.dit_forward_input;
  // Direct fields are the wire oracle: using only
  // DiTGenerationParams::operator== could conceal a transport omission if that
  // operator also missed the field.
  const auto expect_text_params = [](const DiTGenerationParams& restored) {
    EXPECT_EQ(restored.max_new_tokens, 96);
    EXPECT_EQ(restored.diffusion_steps, 12);
    EXPECT_FLOAT_EQ(restored.temperature, 0.6F);
    EXPECT_EQ(restored.top_k, 32);
    EXPECT_FLOAT_EQ(restored.top_p, 0.85F);
    EXPECT_FLOAT_EQ(restored.repetition_penalty, 1.2F);
    EXPECT_TRUE(restored.seed_is_set);
    EXPECT_EQ(restored.seed, 1234567);
  };
  expect_text_params(unpacked_dit_input.generation_params);
  EXPECT_EQ(unpacked_dit_input.generation_params, params);
  ASSERT_EQ(unpacked_dit_input.media_sources.size(), 3u);
  EXPECT_EQ(unpacked_dit_input.media_sources.at(0).name, "prompt_video");
  EXPECT_EQ(unpacked_dit_input.media_sources.at(0).modality, "video");
  EXPECT_EQ(unpacked_dit_input.media_sources.at(1).name, "image");
  EXPECT_EQ(unpacked_dit_input.media_sources.at(2).name, "mask_image");
  EXPECT_TRUE(torch::equal(unpacked_dit_input.media_sources.at(0).tensor,
                           dit_input.media_sources.at(0).tensor));
  EXPECT_EQ(unpacked_dit_input.media_sources.at(0).parameters,
            dit_input.media_sources.at(0).parameters);
  ASSERT_EQ(unpacked_dit_input.tensor_sources.size(), 2u);
  EXPECT_TRUE(
      torch::equal(*unpacked_dit_input.tensor_sources.get("prompt_embed"),
                   *dit_input.tensor_sources.get("prompt_embed")));
  EXPECT_EQ(unpacked_dit_input.tensor_sources.get_named_tensor("prompt_embed")
                ->get()
                .parameters,
            dit_input.tensor_sources.get_named_tensor("prompt_embed")
                ->get()
                .parameters);
  EXPECT_TRUE(torch::equal(*unpacked_dit_input.tensor_sources.get("latent"),
                           *dit_input.tensor_sources.get("latent")));
}

TEST(BatchPackedInputTest, PackedProtoLazyToPreservesJsonMetadata) {
  PackedDecodeInput fixture;
  ForwardInput input = fixture.make_decode_input(/*num_sequences=*/1);
  JsonObjectGrammar grammar({"{", "}", "stop"}, /*stop_token_ids=*/{2});
  JsonObjectGrammarState state = grammar.initial_state();
  ASSERT_TRUE(state.accept_token(/*open_object=*/0));
  input.json_object_state_snapshots = {state.snapshot()};
  input.sample_sequence_ids = {"req-json#0"};
  input.sample_prior_output_rows = {-1};

  proto::PackedForwardInput packed_input;
  ASSERT_TRUE(forward_input_to_packed_proto(input, &packed_input));

  ForwardInput lazy_input;
  packed_proto_to_forward_input(
      packed_input, lazy_input, torch::Device(torch::kCPU), nullptr);
  EXPECT_TRUE(lazy_input.runtime_.input_host_buffer_has_layout);
  EXPECT_TRUE(lazy_input.json_object_state_snapshots.empty());

  const ForwardInput materialized_input =
      lazy_input.to(torch::Device(torch::kCPU), torch::kFloat32);
  ASSERT_EQ(materialized_input.json_object_state_snapshots.size(), 1u);
  EXPECT_EQ(materialized_input.json_object_state_snapshots[0].token_ids,
            std::vector<int32_t>({0}));
  EXPECT_FALSE(
      materialized_input.json_object_state_snapshots[0].reasoning_enabled);
  EXPECT_EQ(materialized_input.sample_sequence_ids,
            std::vector<std::string>({"req-json#0"}));
  EXPECT_EQ(materialized_input.sample_prior_output_rows,
            std::vector<int32_t>({-1}));
}

TEST(BatchPackedInputTest, TypedBlockTablesRoundTripsAllFourBlockTypes) {
  PackedDecodeInput fixture;
  ForwardInput input = fixture.make_decode_input(/*num_sequences=*/2);
  ASSERT_EQ(input.input_params.meta.num_sequences, 2);

  const torch::Tensor kv = torch::tensor({{1, 2}, {3, -1}}, torch::kInt32);
  const torch::Tensor swa = torch::tensor({{-1, 10}, {11, 12}}, torch::kInt32);
  const torch::Tensor lin = torch::tensor({{7, 3}, {8, 4}}, torch::kInt32);
  const torch::Tensor emb = torch::tensor({{21}, {22}}, torch::kInt32);
  input.input_params.host_block_tables.set(BlockType::KV, kv);
  input.input_params.host_block_tables.set(BlockType::SWA, swa);
  input.input_params.host_block_tables.set(BlockType::LINEAR, lin);
  input.input_params.host_block_tables.set(BlockType::EMBEDDING, emb);
  input.input_params.attention.host.block_tables = torch::Tensor();
  input.input_params.attention.device.block_tables = torch::Tensor();
  input.input_params.embedding.embedding_ids = {21, 22};
  input.input_params.embedding.linear_state_ids = {7, 8};
  input.input_params.embedding.linear_state_read_ids = {3, 4};

  proto::PackedForwardInput packed_input;
  ASSERT_TRUE(forward_input_to_packed_proto(input, &packed_input));

  ForwardInput lazy_input;
  packed_proto_to_forward_input(
      packed_input, lazy_input, torch::Device(torch::kCPU), nullptr);
  ForwardInput unpacked_input;
  ASSERT_TRUE(detail::unpack_from_input_host_buffer(
      lazy_input,
      torch::Device(torch::kCPU),
      torch::kFloat32,
      unpacked_input,
      /*materialize_device_buffer=*/false));

  const auto& tables = unpacked_input.input_params.host_block_tables;
  ASSERT_TRUE(tables.contains(BlockType::KV));
  ASSERT_TRUE(tables.contains(BlockType::SWA));
  ASSERT_TRUE(tables.contains(BlockType::LINEAR));
  ASSERT_TRUE(tables.contains(BlockType::EMBEDDING));
  EXPECT_TRUE(torch::equal(tables.at(BlockType::KV), kv));
  EXPECT_TRUE(torch::equal(tables.at(BlockType::SWA), swa));
  EXPECT_TRUE(torch::equal(tables.at(BlockType::LINEAR), lin));
  EXPECT_TRUE(torch::equal(tables.at(BlockType::EMBEDDING), emb));
  EXPECT_FALSE(
      unpacked_input.input_params.attention.host.block_tables.defined());
  EXPECT_EQ(unpacked_input.input_params.embedding.embedding_ids,
            std::vector<int32_t>({21, 22}));
  EXPECT_EQ(unpacked_input.input_params.embedding.linear_state_ids,
            std::vector<int32_t>({7, 8}));
  EXPECT_EQ(unpacked_input.input_params.embedding.linear_state_read_ids,
            std::vector<int32_t>({3, 4}));

  ModelInputParams device_params =
      unpacked_input.input_params.to(torch::Device(torch::kCPU));
  ASSERT_TRUE(device_params.device_block_tables.contains(BlockType::KV));
  ASSERT_TRUE(device_params.device_block_tables.contains(BlockType::SWA));
  EXPECT_TRUE(
      torch::equal(device_params.device_block_tables.at(BlockType::KV), kv));
  EXPECT_TRUE(
      torch::equal(device_params.device_block_tables.at(BlockType::SWA), swa));
  EXPECT_TRUE(torch::equal(device_params.embedding.linear_state_indices,
                           torch::tensor({7, 8}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(device_params.embedding.linear_state_read_indices,
                           torch::tensor({3, 4}, torch::kInt32)));
  // Auxiliary SWA must not hide the target's selected KV table in transport.
  input.input_params.attention.host.block_tables = kv;
  input.input_params.attention.device.block_tables = kv;
  ASSERT_TRUE(forward_input_to_packed_proto(input, &packed_input));
  packed_proto_to_forward_input(
      packed_input, lazy_input, torch::Device(torch::kCPU), nullptr);
  ASSERT_TRUE(detail::unpack_from_input_host_buffer(
      lazy_input,
      torch::Device(torch::kCPU),
      torch::kFloat32,
      unpacked_input,
      /*materialize_device_buffer=*/false));
  EXPECT_TRUE(unpacked_input.input_params.attention.host.block_tables.is_same(
      unpacked_input.input_params.host_block_tables.at(BlockType::KV)));
  EXPECT_TRUE(torch::equal(
      unpacked_input.input_params.host_block_tables.at(BlockType::SWA), swa));

  // A model-owned placeholder is not a selection of the typed KV table.
  input.input_params.attention.host.block_tables = torch::Tensor();
  input.input_params.attention.device.block_tables =
      torch::zeros({1, 1}, torch::kInt32);
  ASSERT_TRUE(forward_input_to_packed_proto(input, &packed_input));
  packed_proto_to_forward_input(
      packed_input, lazy_input, torch::Device(torch::kCPU), nullptr);
  ASSERT_TRUE(detail::unpack_from_input_host_buffer(
      lazy_input,
      torch::Device(torch::kCPU),
      torch::kFloat32,
      unpacked_input,
      /*materialize_device_buffer=*/false));
  EXPECT_FALSE(
      unpacked_input.input_params.attention.host.block_tables.defined());
}

TEST(BatchPackedInputTest, TypedBlockTablesEnforcesSSOTAndOwnershipInvariants) {
  ModelInputParams params;
  torch::Tensor kv = torch::tensor({{1, 2}, {3, 4}}, torch::kInt32);
  torch::Tensor lin = torch::tensor({{10, 9}, {12, 11}}, torch::kInt32);
  torch::Tensor emb = torch::tensor({{31}, {32}}, torch::kInt32);

  params.host_block_tables.set(BlockType::LINEAR, lin);
  params.host_block_tables.set(BlockType::KV, kv);
  params.host_block_tables.set(BlockType::EMBEDDING, emb);
  params.attention.host.block_tables = kv;
  params.attention.device.block_tables = kv;

  // Entries remain sorted by BlockType regardless of insertion order.
  ASSERT_EQ(params.host_block_tables.entries().size(), 3u);
  EXPECT_EQ(params.host_block_tables.entries()[0].block_type, BlockType::KV);
  EXPECT_EQ(params.host_block_tables.entries()[1].block_type,
            BlockType::EMBEDDING);
  EXPECT_EQ(params.host_block_tables.entries()[2].block_type,
            BlockType::LINEAR);

  // Stale legacy vectors must NOT overwrite authoritative host_block_tables.
  params.embedding.embedding_ids = {99, 100};
  params.embedding.linear_state_ids = {77, 78};
  params.embedding.linear_state_read_ids = {66, 67};
  TypedBlockTables exported = params.resolve_host_block_tables_for_export();
  EXPECT_TRUE(torch::equal(exported.at(BlockType::EMBEDDING), emb));
  EXPECT_TRUE(torch::equal(exported.at(BlockType::LINEAR), lin));

  // Missing BlockTypes in host_block_tables still backfill from legacy mirrors.
  ModelInputParams legacy_only;
  legacy_only.embedding.embedding_ids = {41, 42};
  legacy_only.embedding.linear_state_ids = {5, 6};
  legacy_only.embedding.linear_state_read_ids = {1, 2};
  TypedBlockTables backfilled =
      legacy_only.resolve_host_block_tables_for_export();
  EXPECT_TRUE(torch::equal(backfilled.at(BlockType::EMBEDDING),
                           torch::tensor({{41}, {42}}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(backfilled.at(BlockType::LINEAR),
                           torch::tensor({{5, 1}, {6, 2}}, torch::kInt32)));

  // to(device) shares attention.device.block_tables with
  // device_block_tables[KV] and keeps host_block_tables zero-copy on CPU.
  // An auxiliary SWA table must not disable sharing the target's KV table.
  params.host_block_tables.set(
      BlockType::SWA, torch::tensor({{-1, 5}, {-1, 6}}, torch::kInt32));
  ModelInputParams moved = params.to(torch::Device(torch::kCPU));
  EXPECT_TRUE(moved.host_block_tables.at(BlockType::KV).is_same(kv));
  EXPECT_TRUE(moved.attention.device.block_tables.is_same(
      moved.device_block_tables.at(BlockType::KV)));

  // Non-2D or non-int32 tensors are rejected by TypedBlockTables::set().
  TypedBlockTables checked;
  EXPECT_DEATH(checked.set(BlockType::KV, torch::zeros({2}, torch::kInt32)),
               "must be 2D");
  EXPECT_DEATH(checked.set(BlockType::KV, torch::zeros({2, 2}, torch::kFloat)),
               "must be int32");
}

#if defined(USE_MUSA)
TEST(MusaPinnedStagingTest, SameThreadCrossDeviceWrapAround) {
  static std::once_flag f;
  std::call_once(f, [] {
    c10::register_privateuse1_backend("musa");
    at::detail::getMUSAHooks();
    at::globalContext().lazyInitDevice(c10::DeviceType::PrivateUse1);
  });
  const auto* impl =
      c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1);
  ASSERT_NE(impl, nullptr);
  const c10::Device d0(c10::DeviceType::PrivateUse1, 0),
      d1(c10::DeviceType::PrivateUse1, 1);
  auto o0 = torch::TensorOptions().device(d0).dtype(torch::kLong);
  torch::Tensor i64, h1, h2, pin, p1 = torch::empty({3}, o0.dtype(torch::kInt)),
                                  p2 = torch::empty({2}, o0);
  ASSERT_TRUE(musa_pinned_staging::try_stage_int32_vector({3, 7}, o0, i64));
  EXPECT_EQ(i64.device(), d0);
  EXPECT_EQ(i64.to(torch::kCPU)[1].item<int64_t>(), 7);
  ASSERT_TRUE(musa_pinned_staging::try_stage_packed_int32_pair(
      {1, 2, 3}, {4, 5}, h1, h2, p1, p2));
  EXPECT_EQ(p2.to(torch::kCPU)[1].item<int64_t>(), 5);
  if (impl->deviceCount() >= 2) {
    musa_pinned_staging::PinRing<8> ring;
    for (int i = 0; i < 16; ++i) {
      const auto& dev = i < 8 ? d0 : d1;
      auto op = torch::TensorOptions().device(dev).dtype(torch::kLong);
      torch::Tensor x64, x32;
      ASSERT_TRUE(
          musa_pinned_staging::try_stage_int64_vector({i, i + 100}, op, x64));
      ASSERT_TRUE(musa_pinned_staging::try_stage_int32_vector(
          {i, i + 200}, op.dtype(torch::kInt), x32));
      EXPECT_EQ(x64.device(), dev);
      EXPECT_EQ(x32.device(), dev);
      EXPECT_EQ(x64.to(torch::kCPU)[1].item<int64_t>(), i + 100);
      EXPECT_EQ(x32.to(torch::kCPU)[1].item<int32_t>(), i + 200);
      int idx = -1;
      musa_pinned_staging::acquire_pin_slot(ring, dev, 64, 16, pin, idx);
      ASSERT_GE(idx, 0);
      EXPECT_FALSE(ring.slots[idx].dma_done.has_value());
      musa_pinned_staging::mark_pin_slot_in_flight(ring, idx, dev);
      EXPECT_EQ(ring.slots[idx].device_index, dev.index());
      impl->synchronizeStream(impl->getStream(dev));
    }
  }
  musa_pinned_staging::clear_thread_local_pin_rings();
}
#endif
}  // namespace xllm
