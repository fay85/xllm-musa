/* Copyright 2026 The xLLM Authors.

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
#include <pybind11/embed.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include <torch/torch.h>

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/kernels/xllm_torch_ops.h"
#include "core/layers/common/attention_metadata.h"
#include "core/runtime/forward_params.h"
#include "core/runtime/py_attention_metadata.h"
#include "models/llm/py_causal_lm.h"

namespace py = pybind11;

namespace xllm::mtp_async {
namespace {

constexpr int32_t kBlockSize = 4;

void prepend_python_model_path() {
  std::filesystem::path repo_root(__FILE__);
  for (int32_t depth = 0; depth < 5; ++depth) {
    repo_root = repo_root.parent_path();
  }
  py::list sys_path = py::module_::import("sys").attr("path");
  sys_path.attr("insert")(0, repo_root.string());
}

TEST(MtpAsyncInputBuilderTest, V41EngramLookbackViewOwnsRequestRows) {
  if (!Py_IsInitialized()) {
    setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0", /*overwrite=*/1);
    Py_InitializeEx(/*initsigs=*/0);
  }
  py::gil_scoped_acquire gil;
  auto metadata = std::make_shared<layer::AttentionMetadata>();
  metadata->slot_mapping = torch::zeros({2}, torch::kInt32);
  ModelInputParams params;
  params.execution_batch.num_reqs = 2;
  params.execution_batch.num_computed_tokens = {25, 35};
  params.embedding.engram_lookback_token_ids = {24, 23, 34, 33};
  PyAttentionMetadataView view(metadata, params);
  params.embedding.engram_lookback_token_ids.assign(4, -1);
  params.execution_batch.num_computed_tokens.assign(2, -1);
  const torch::Tensor history =
      view.engram_lookback_token_ids().cast<torch::Tensor>();
  const torch::Tensor positions =
      view.engram_lookback_positions().cast<torch::Tensor>();
  EXPECT_TRUE(torch::equal(history,
                           torch::tensor({{24, 23}, {34, 33}}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(positions, torch::tensor({25, 35}, torch::kInt32)));
}

TEST(MtpAsyncInputBuilderTest, PybindViewOwnsGlobalDpKvMaxSequenceLengths) {
  if (!Py_IsInitialized()) {
    setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0", /*overwrite=*/1);
    Py_InitializeEx(/*initsigs=*/0);
  }
  py::gil_scoped_acquire gil;
  py::module_ main_module = py::module_::import("__main__");
  if (!py::hasattr(main_module, "AttentionMetadataView")) {
    register_attention_metadata_views(main_module);
  }

  auto empty_metadata = std::make_shared<layer::AttentionMetadata>();
  py::object empty_view = py::cast(PyAttentionMetadataView(empty_metadata));
  EXPECT_TRUE(empty_view.attr("dp_global_kv_max_seq_lens")
                  .cast<std::vector<int32_t>>()
                  .empty());
  ModelInputParams empty_params;
  py::object empty_params_view = py::cast(
      PyAttentionMetadataView(std::move(empty_metadata), empty_params));
  EXPECT_TRUE(empty_params_view.attr("dp_global_kv_max_seq_lens")
                  .cast<std::vector<int32_t>>()
                  .empty());
  const std::vector<std::vector<int32_t>> histories = {{32769, 0}, {0, 32769}};
  for (const std::vector<int32_t>& expected : histories) {
    py::object py_metadata;
    {
      auto metadata = std::make_shared<layer::AttentionMetadata>();
      metadata->kv_seq_lens_vec = {1};
      metadata->max_seq_len = 1;
      metadata->is_dummy = true;

      ModelInputParams params;
      params.parallel.dp_global_token_nums = {expected[0] == 0 ? 0 : 1,
                                              expected[1] == 0 ? 0 : 1};
      params.parallel.dp_global_kv_max_seq_lens = expected;
      PyAttentionMetadataView view(std::move(metadata), params);
      EXPECT_EQ(view.dp_global_kv_max_seq_lens(), expected);
      EXPECT_EQ(view.dp_execution_token_counts(), (std::vector<int32_t>{1, 1}));
      py_metadata = py::cast(std::move(view));

      params.parallel.dp_global_kv_max_seq_lens = {7, 9};
      EXPECT_EQ(py_metadata.attr("dp_global_kv_max_seq_lens")
                    .cast<std::vector<int32_t>>(),
                expected);
    }

    EXPECT_EQ(py_metadata.attr("dp_global_kv_max_seq_lens")
                  .cast<std::vector<int32_t>>(),
              expected);
    py::list lengths = py_metadata.attr("dp_global_kv_max_seq_lens");
    lengths[0] = py::int_(/*value=*/123);
    EXPECT_EQ(py_metadata.attr("dp_global_kv_max_seq_lens")
                  .cast<std::vector<int32_t>>(),
              expected);
    EXPECT_THROW(
        py::setattr(py_metadata, "dp_global_kv_max_seq_lens", py::none()),
        py::error_already_set);
  }
}

TEST(MtpAsyncInputBuilderTest, PybindViewExposesLinearStateReadAndWriteSlots) {
  ensure_xllm_torch_ops_registered();
  if (!Py_IsInitialized()) {
    setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0", 1);
    Py_InitializeEx(0);
  }
  py::gil_scoped_acquire gil;
  prepend_python_model_path();
  py::module_::import("xllm.python._npu_bootstrap");
  py::module_::import("xllm.python").attr("initialize_runtime")();
  py::module_ main_module = py::module_::import("__main__");
  if (!py::hasattr(main_module, "AttentionMetadataView")) {
    register_attention_metadata_views(main_module);
  }

  auto metadata = std::make_shared<layer::AttentionMetadata>();
  metadata->is_prefill = true;
  metadata->is_dummy = true;

  ModelInputParams params;
  params.embedding.linear_state_ids = {3, 7};
  params.embedding.linear_state_indices = torch::tensor({3, 7}, torch::kInt);
  params.embedding.linear_state_read_ids = {2, 6};
  params.meta.batch_forward_type = BatchForwardType::PREFILL;

  py::object py_metadata = py::cast(PyAttentionMetadataView(metadata, params));
  EXPECT_TRUE(torch::equal(
      py_metadata.attr("linear_state_indices").cast<torch::Tensor>(),
      torch::tensor({3, 7}, torch::kInt)));
  EXPECT_TRUE(torch::equal(
      py_metadata.attr("linear_state_read_indices").cast<torch::Tensor>(),
      torch::tensor({2, 6}, torch::kInt)));
  EXPECT_TRUE(py_metadata.attr("is_dummy").cast<bool>());
  EXPECT_TRUE(py_metadata.attr("num_accepted_tokens").is_none());

  params.num_accepted_tokens = torch::tensor({4, 2}, torch::kInt);
  py::object accepted_metadata =
      py::cast(PyAttentionMetadataView(metadata, params));
  torch::Tensor accepted_counts =
      accepted_metadata.attr("num_accepted_tokens").cast<torch::Tensor>();
  EXPECT_EQ(accepted_counts.data_ptr(), params.num_accepted_tokens.data_ptr());
  EXPECT_TRUE(torch::equal(accepted_counts, params.num_accepted_tokens));
  params.num_accepted_tokens.fill_(1);
  EXPECT_TRUE(torch::equal(accepted_counts, torch::ones({2}, torch::kInt)));
}

TEST(MtpAsyncInputBuilderTest, PybindViewSelectsExpandedGraphMetadata) {
  ensure_xllm_torch_ops_registered();
  if (!Py_IsInitialized()) {
    setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0", 1);
    Py_InitializeEx(0);
  }
  py::gil_scoped_acquire gil;
  prepend_python_model_path();
  py::module_::import("xllm.python._npu_bootstrap");
  py::module_::import("xllm.python").attr("initialize_runtime")();
  py::module_ main_module = py::module_::import("__main__");
  if (!py::hasattr(main_module, "AttentionMetadataView")) {
    register_attention_metadata_views(main_module);
  }

  auto metadata = std::make_shared<layer::AttentionMetadata>();
  metadata->slot_mapping = torch::arange(4, torch::kInt);
  metadata->expanded_decode.kv_seq_lens =
      torch::tensor({3, 4, 7, 8}, torch::kInt);
  metadata->expanded_decode.block_table =
      torch::tensor({{10, 11}, {10, 11}, {20, 21}, {20, 21}}, torch::kInt);
  metadata->expanded_decode.paged_kv_indptr =
      torch::tensor({0, 1, 2, 4, 6}, torch::kInt);
  metadata->expanded_decode.paged_kv_indices =
      torch::tensor({10, 10, 20, 21, 20, 21}, torch::kInt);
  metadata->expanded_decode.paged_kv_last_page_len =
      torch::tensor({3, 4, 3, 4}, torch::kInt);
  metadata->expanded_decode.kv_seq_lens_host_vec = {3, 4, 7, 8};
  metadata->expanded_decode.kv_seq_lens_host =
      torch::tensor({3, 4, 7, 8}, torch::kInt);

  py::module_ runner_module = py::module_::import(
      "xllm.python.model_executor.runners.decode_acl_graph");
  py::object runner_class = runner_module.attr("DecodeAclGraphRunner");
  py::object runner = runner_class.attr("__new__")(runner_class);
  py::module_ types = py::module_::import("types");
  runner.attr("model") = types.attr("SimpleNamespace")();
  runner.attr("attention_backend") = types.attr("SimpleNamespace")(
      py::arg("page_size") = kBlockSize, py::arg("is_mla") = false);

  ModelInputParams params;
  params.num_accepted_tokens = torch::tensor({1, 2}, torch::kInt);
  py::object py_metadata = py::cast(PyAttentionMetadataView(metadata, params));
  EXPECT_TRUE(torch::equal(
      py_metadata.attr("num_accepted_tokens").cast<torch::Tensor>(),
      params.num_accepted_tokens));
  py::object expanded =
      runner_module.attr(/*key=*/"resolve_expanded_decode_metadata")(
          py_metadata, py::arg(/*name=*/"block_size") = kBlockSize);
  py::object selected =
      runner.attr(/*key=*/"_decode_metadata")(py_metadata, expanded);

  EXPECT_TRUE(
      torch::equal(selected.attr(/*key=*/"block_table").cast<torch::Tensor>(),
                   metadata->expanded_decode.block_table));
  EXPECT_TRUE(
      torch::equal(selected.attr(/*key=*/"kv_seq_lens").cast<torch::Tensor>(),
                   metadata->expanded_decode.kv_seq_lens));
  EXPECT_EQ(selected.attr(/*key=*/"kv_seq_lens_host_values")
                .cast<std::vector<int32_t>>(),
            metadata->expanded_decode.kv_seq_lens_host_vec);
  EXPECT_TRUE(torch::equal(
      selected.attr(/*key=*/"paged_kv_indptr").cast<torch::Tensor>(),
      metadata->expanded_decode.paged_kv_indptr));
}

TEST(MtpAsyncInputBuilderTest, PybindViewDecodeStepStaysKvShardFree) {
  // M11.3 Route B pin: an MLA decode step never carries KV-shard metadata.
  // PyExecutorImpl::run attaches KVShardBatchMetadata only for prefill-ish
  // MLA batches under an active CP group (cp_size > 1 && kv_split_size > 1)
  // or for dense non-MLA DCP steps, so the cp_size == 1 + kv_split_size > 1
  // decode shape reaches Python with has_kv_shard=False and
  // kv_split_size=1 -- the C++ shard fields stay inert on decode by
  // construction, and SfaDcpAttentionBackend (the only backend selected for
  // that shape) localizes its own slots in prepare() instead of reading
  // them. A regression that arms decode-side shard metadata would flip
  // these accessors and break m11's replicated index-write contract.
  if (!Py_IsInitialized()) {
    setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0", 1);
    Py_InitializeEx(0);
  }
  py::gil_scoped_acquire gil;

  auto decode_metadata = std::make_shared<layer::AttentionMetadata>();
  decode_metadata->is_prefill = false;
  decode_metadata->is_chunked_prefill = false;
  decode_metadata->kv_seq_lens_vec = {4};
  decode_metadata->max_seq_len = 4;
  PyAttentionMetadataView decode_view(decode_metadata);

  EXPECT_FALSE(decode_view.has_kv_shard());
  EXPECT_EQ(decode_view.kv_split_size(), 1);
  EXPECT_EQ(decode_view.kv_split_rank(), 0);
  EXPECT_TRUE(decode_view.local_slot_mapping().is_none());

  // Contrast: the prefill PCP shape the builder does serve. The same view
  // must expose the shard verbatim, so the decode result above is the
  // builder's phase gate at work, not a view that ignores shard metadata.
  auto prefill_metadata = std::make_shared<layer::AttentionMetadata>();
  prefill_metadata->is_prefill = true;
  prefill_metadata->is_chunked_prefill = false;
  auto shard = std::make_shared<layer::KVShardBatchMetadata>();
  shard->kv_split_size = 2;
  shard->kv_split_rank = 1;
  shard->local_slot_mapping = torch::tensor({0, -1}, torch::kLong);
  prefill_metadata->kv_shard_batch_metadata = shard;
  PyAttentionMetadataView prefill_view(prefill_metadata);

  EXPECT_TRUE(prefill_view.has_kv_shard());
  EXPECT_EQ(prefill_view.kv_split_size(), 2);
  EXPECT_EQ(prefill_view.kv_split_rank(), 1);
  EXPECT_TRUE(
      torch::equal(prefill_view.local_slot_mapping().cast<torch::Tensor>(),
                   shard->local_slot_mapping));
}

}  // namespace
}  // namespace xllm::mtp_async
