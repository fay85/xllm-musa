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

#include "core/runtime/py_executor_impl.h"

#include <folly/ScopeGuard.h>
#include <glog/logging.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/python.h>

#include <algorithm>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/framework/batch/decode_input_builder.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/kv_cache/kv_cache_estimation.h"
#include "core/framework/kv_cache/kv_shard_layout.h"
#include "core/framework/kv_cache/prefill_layerwise_kv_cache.h"
#include "core/framework/model/model_sampling_input.h"
#include "core/framework/weight_streaming/weight_stream_runtime.h"
#include "core/layers/common/attention_metadata.h"
#include "core/layers/common/attention_metadata_builder.h"
#include "core/layers/common/kv_shard_batch_metadata.h"
#include "core/platform/platform.h"
#include "core/runtime/decode_graph_bucket.h"
#include "core/runtime/py_attention_metadata.h"
#include "core/runtime/py_input_batch.h"
#include "core/util/pybind_helper.h"
#include "core/util/utils.h"
#include "models/llm/py_causal_lm.h"

namespace py = pybind11;

namespace xllm {

PyExecutorImpl::PyExecutorImpl(CausalLM* model,
                               const ModelArgs& args,
                               const torch::Device& device,
                               const runtime::Options& options)
    : py_causal_lm_(dynamic_cast<PyCausalLM*>(model)),
      args_(args),
      device_(device),
      options_(options),
      enable_mla_(args.enable_mla()) {
  CHECK(py_causal_lm_ != nullptr) << "PyExecutorImpl requires PyCausalLM";

  py::gil_scoped_acquire gil;
  if (py_causal_lm_->model_config()["is_multimodal"].cast<bool>()) {
    const bool log_image_encode_stats =
        !options.is_draft_engine() &&
        py_causal_lm_->parallel_config()["tp_rank"].cast<int32_t>() == 0 &&
        py_causal_lm_->parallel_config()["cp_rank"].cast<int32_t>() == 0;
    multimodal_executor_ = std::make_unique<PyMultimodalExecutor>(
        py_causal_lm_->python_model(),
        py_causal_lm_->cache_multimodal_embeddings()
            ? options.encoder_cache_bytes()
            : 0,
        /*single_rank=*/options.world_size() == 1,
        device_,
        log_image_encode_stats,
        py_causal_lm_->parallel_config()["dp_rank"].cast<int32_t>());
  }
  py::module_::import("xllm_runtime");
  use_v2_ = ModelConfig::is_python_v2_model_impl(
      ModelConfig::get_instance().model_impl());
  LOG(INFO) << "Python executor v2 routing: " << use_v2_;
  py::module_ executor_module =
      py::module_::import(use_v2_ ? "xllm.python_v2.python_v2_executor"
                                  : "xllm.python.model_executor.executor");
  py_model_output_type_ =
      py::module_::import("xllm.python.model_executor.model_output")
          .attr("ModelOutput");
  py::dict executor_config =
      py_causal_lm_->model_config().attr(/*key=*/"copy")();
  const py::object& parallel_config = py_causal_lm_->parallel_config();
  executor_config[/*key=*/"is_draft_engine"] = options_.is_draft_engine();
  executor_config[/*key=*/"num_speculative_tokens"] =
      options_.num_speculative_tokens();
  executor_config[/*key=*/"num_draft_steps"] = options_.num_draft_steps();
  const int64_t tokens_per_sequence =
      SpeculativeConfig::num_decode_tokens_per_req(
          options_.num_speculative_tokens(),
          options_.speculative_algorithm(),
          options_.is_draft_engine());
  executor_config["decode_tokens_per_req"] = tokens_per_sequence;
  const auto& execution_config = ExecutionConfig::get_instance();
  int32_t max_executor_rows = options_.max_seqs_per_batch();
  int32_t executor_row_limit =
      ExecutionConfig::get_instance().acl_graph_decode_batch_size_limit();
  const bool glm_loop_draft =
      options_.is_draft_engine() &&
      executor_config["model_type"].cast<std::string>() == "glm_loop_mtp";
  const int32_t draft_width =
      glm_loop_draft && executor_config["enable_graph"].cast<bool>()
          ? options_.num_draft_steps() + 1
          : 1;
  if (!execution_config.graph_capture_sizes().empty() &&
      executor_config["enable_graph"].cast<bool>()) {
    std::vector<int32_t> capture_sizes;
    if (glm_loop_draft) {
      const int32_t draft_rows =
          std::min(max_executor_rows, std::max<int32_t>(1, executor_row_limit));
      capture_sizes.push_back(draft_rows);
      if (draft_width > 1) {
        capture_sizes.push_back(draft_width * draft_rows);
      }
    } else {
      capture_sizes = Platform::graph_capture_size_unit() ==
                              GraphCaptureSizeUnit::REQUESTS_PER_DP_RANK
                          ? execution_config.graph_capture_sizes()
                          : runtime::get_decode_graph_capture_sizes(
                                options_, tokens_per_sequence);
    }
    executor_config[/*key=*/"graph_capture_sizes"] = std::move(capture_sizes);
  }
  max_executor_rows *= draft_width;
  executor_row_limit *= draft_width;
  if (use_v2_) {
    executor_config.attr(/*key=*/"update")(parallel_config);
    py_executor_ = executor_module.attr(/*key=*/"PythonV2Executor")(
        py_causal_lm_->python_model(),
        executor_config,
        max_executor_rows,
        executor_row_limit);
  } else {
    py_executor_ = executor_module.attr(/*key=*/"ModelExecutor")(
        py_causal_lm_->python_model(),
        executor_config,
        max_executor_rows,
        executor_row_limit,
        py::arg(/*name=*/"parallel_config") = parallel_config);
  }
}

PyExecutorImpl::~PyExecutorImpl() {
  if (PyCausalLM::active_instance() == py_causal_lm_) {
    PyCausalLM::set_active_instance(nullptr);
  }
  clear_python_object(py_executor_);
  clear_python_object(py_model_output_type_);
}

bool PyExecutorImpl::supports_device_only_decode_inputs() const {
  py::gil_scoped_acquire gil;
  return py_executor_
      .attr("supports_device_only_decode_inputs")(options_.block_size())
      .cast<bool>();
}

bool PyExecutorImpl::supports_unscaled_fp8_kv_cache() const {
  if (!use_v2_) {
    return false;
  }
  py::gil_scoped_acquire gil;
  if (!py::hasattr(py_executor_, "supports_unscaled_fp8_kv_cache")) {
    return false;
  }
  return py_executor_.attr("supports_unscaled_fp8_kv_cache")().cast<bool>();
}

void PyExecutorImpl::set_device_only_decode_inputs(bool enabled) {
  py::gil_scoped_acquire gil;
  py_executor_.attr("set_device_only_decode_inputs")(enabled);
}

namespace {
py::tuple make_py_layer_cache_tuple(const KVCache& kv) {
  return py::make_tuple(optional_tensor(kv.get_k_cache()),
                        optional_tensor(kv.get_v_cache()),
                        optional_tensor(kv.get_index_cache()),
                        optional_tensor(kv.get_conv_cache()),
                        optional_tensor(kv.get_ssm_cache()),
                        optional_tensor(kv.get_swa_cache()),
                        optional_tensor(kv.get_compress_kv_state()),
                        optional_tensor(kv.get_compress_score_state()),
                        optional_tensor(kv.get_compress_index_kv_state()),
                        optional_tensor(kv.get_compress_index_score_state()),
                        optional_tensor(kv.get_indexer_cache_scale()),
                        optional_tensor(kv.get_kpool_tail()));
}
}  // namespace

void PyExecutorImpl::bind_kv_caches(const std::vector<KVCache>& kv_caches) {
  int64_t num_layers = static_cast<int64_t>(kv_caches.size());
  if (!kv_bound_) {
    py::list kv_caches_py;
    py::dict request_states;
    const bool bind_request_states =
        py::hasattr(py_executor_, "supports_request_state_binding") &&
        py_executor_.attr("supports_request_state_binding")().cast<bool>();
    const bool supports_decode_host_kv =
        device_.is_privateuseone() && (args_.model_type() == "glm_moe_dsa" ||
                                       is_glm5_next_target_model(args_));
    for (const auto& kv : kv_caches) {
      const auto key = kv.get_k_cache();
      if (supports_decode_host_kv && key.defined() && key.device().is_cpu()) {
        decode_host_kv_blocks_ = key.size(0);
      }
      // Slot order must match ``LayerCache`` on the Python side.
      // Keep this order synchronized with LayerCache/_LAYER_CACHE_SLOTS.
      // Generic caches use the first five entries; DeepSeek-V4 uses the
      // next six, and GLM5 uses the final KPOOL_TAIL entry.
      kv_caches_py.append(make_py_layer_cache_tuple(kv));
      if (bind_request_states && kv.request_state_slots() > 0) {
        py::dict layer_states;
        kv.for_each_request_state(
            [&](KVCacheTensorRole role, const torch::Tensor& tensor) {
              layer_states[py::str(role.to_string())] = py::cast(tensor);
            });
        request_states[py::int_(kv_caches_py.size() - 1)] =
            std::move(layer_states);
      }
    }
    py::dict kwargs;
    if (!request_states.empty()) {
      kwargs["request_states"] = std::move(request_states);
    }
    if (decode_host_kv_blocks_ > 0) {
      py_executor_.attr("bind_kv_caches")(
          kv_caches_py,
          py::make_tuple(runtime::get_dsa_decode_selection_rows(options_),
                         effective_index_topk(args_),
                         kDecodeDsaSelectionTokens,
                         options_.block_size()),
          **kwargs);
    } else {
      py_executor_.attr("bind_kv_caches")(kv_caches_py, **kwargs);
    }
    kv_bound_ = true;
    kv_layer_count_ = num_layers;
  } else {
    CHECK_EQ(num_layers, kv_layer_count_)
        << "KV cache layer count changed after initial bind";
  }
}

std::optional<bool> PyExecutorImpl::write_context_kv(
    const torch::Tensor& target_hidden,
    const torch::Tensor& positions,
    const torch::Tensor& slots,
    std::vector<KVCache>& kv_caches,
    const ModelInputParams& params) {
  torch::NoGradGuard no_grad;
  PyCausalLM* previous_instance = PyCausalLM::active_instance();
  auto restore_instance = folly::makeGuard([previous_instance] {
    PyCausalLM::set_active_instance(previous_instance);
  });
  PyCausalLM::set_active_instance(py_causal_lm_);
  py::gil_scoped_acquire gil;
  bind_kv_caches(kv_caches);
  py::object layer_synchronizer = py::none();
#if defined(USE_NPU) || defined(USE_MUSA)
  if (params.parallel.layer_synchronizer != nullptr) {
    layer_synchronizer = py::cast(params.parallel.layer_synchronizer);
  }
#endif
  return py_executor_
      .attr(/*key=*/"write_context_kv")(
          target_hidden, positions, slots, layer_synchronizer)
      .cast<bool>();
}

ModelOutput PyExecutorImpl::run(const torch::Tensor& tokens,
                                const torch::Tensor& positions,
                                std::vector<KVCache>& kv_caches,
                                const ModelInputParams& input_params) {
  // Speculative target execution, profiling and warmup can bypass step_async.
  // Keep the weight context local to the actual forward, not its caller's
  // input.
  std::optional<ModelInputParams> prepared_params;
  std::shared_ptr<WeightForwardContext> local_weight_forward;
  auto retire_weight_forward = folly::makeGuard([&] {
    if (local_weight_forward) {
      try {
        local_weight_forward->finish(false);
      } catch (const std::exception& error) {
        LOG(FATAL) << "Cannot safely retire weight-buffer accesses: "
                   << error.what();
      }
    }
  });
  if (py_causal_lm_->has_weight_streaming() &&
      !input_params.weight_forward_context) {
    prepared_params.emplace(input_params);
    local_weight_forward =
        py_causal_lm_->prepare_weight_forward(*prepared_params);
  }
  const ModelInputParams& params =
      prepared_params ? *prepared_params : input_params;
  torch::NoGradGuard no_grad;
  COUNTER_INC(num_model_execution_total_eager);
  PyCausalLM::set_active_instance(py_causal_lm_);

  std::shared_ptr<layer::AttentionMetadata> attn_metadata =
      params.attn_metadata;
  if (!attn_metadata) {
    // The Python metadata view does not consume the native FIA mask.
    layer::AttentionMetadataBuildOptions options;
    options.materialize_fia_mask = false;
    attn_metadata = std::make_shared<layer::AttentionMetadata>(
        layer::AttentionMetadataBuilder::build(
            params, enable_mla_, std::nullopt, device_, options));
  }
  // The dense-DCP case is a model with no MLA latent cache (Qwen3.5), which
  // needs KV-shard metadata on every step. Replicated drafts keep a complete
  // local KV history despite the target's DCP group, so omit shard metadata.
  // An MLA model with cp_size == 1 has no CP group to shard DSA prefill.
  // Attaching shard metadata there trips the sharded-MLA-prefill guard in
  // npu_paged_attention.py, so MLA requires an active CP group below.
  const bool is_decode_context_parallel =
      !enable_mla_ && py_causal_lm_->cp_size() == 1 &&
      py_causal_lm_->kv_split_size() > 1 &&
      !(options_.is_draft_engine() &&
        SpeculativeConfig::owns_replicated_kv_cache(
            options_.speculative_algorithm()));
  const bool is_mla_prefill_kv_shard =
      enable_mla_ && py_causal_lm_->cp_size() > 1 &&
      !util::is_deepseek_v41_model_type(args_.model_type()) &&
      py_causal_lm_->kv_split_size() > 1 &&
      (attn_metadata->is_prefill || attn_metadata->is_chunked_prefill);
  if (is_decode_context_parallel || is_mla_prefill_kv_shard) {
    const KVShardLayout layout(options_.block_size(),
                               py_causal_lm_->kv_split_size(),
                               py_causal_lm_->kv_split_rank());
    attn_metadata->kv_shard_batch_metadata =
        layer::build_kv_shard_batch_metadata(*attn_metadata, layout);
  }

  py::gil_scoped_acquire gil;

  bind_kv_caches(kv_caches);

  if (decode_host_kv_blocks_ > 0 && !params.meta.is_graph_warmup &&
      !attn_metadata->is_dummy) {
    validate_decode_host_kv_writes(
        params, options_.block_size(), decode_host_kv_blocks_);
  }

  py::object py_metadata = py::cast(PyAttentionMetadataView(
      attn_metadata, params, args_.dummy_token_count()));
  py::object py_input_batch_metadata =
      py::cast(PyInputBatchMetadataView(params));
  py::object sampling_input =
      params.sampling.has_value() ? py::cast(*params.sampling) : py::none();
  py::object input_embedding =
      optional_tensor(params.embedding.input_embedding);
  const auto& execution_tokens = params.graph.input_tokens_override.defined()
                                     ? params.graph.input_tokens_override
                                     : tokens;

  py::object multimodal_inputs =
      multimodal_executor_
          ? multimodal_executor_->prepare(execution_tokens, params)
          : py::none();

  // --- mRoPE: collapse [3, N] decode positions to 1-D ---
  // Only PURE decode collapses to 1-D: decode rows are identical
  // (batch_input_builder get_mrope_positions), and mRoPE(p,p,p) == standard
  // RoPE at p, so a single row feeds the captured aclgraph's 1-D
  // static_positions unchanged. Chunked/mixed prefill (is_prefill=false but
  // is_chunked_prefill=true) still needs the full [3, N] for the Python mRoPE
  // path, so it is excluded here. The 2-D shape itself is the mRoPE signal:
  // non-mRoPE models never receive 2-D positions, so no config flag is needed.
  torch::Tensor positions_arg = positions;
  if (positions.dim() == 2 && uses_flattened_decode_attention(params)) {
    positions_arg = positions.select(/*dim=*/0, /*index=*/0);
  }

  py::object py_sync = py::none();
  // Host-load waits are separate from the PD push completion notifications.
  // Python eager waits before each attention; graph execution waits for all
  // loads before warmup/capture/replay, outside the recorded device graph.
  py::object py_load_sync = py::none();
  if (params.parallel.layer_wise_load_synchronizer) {
    py_load_sync = py::cast(params.parallel.layer_wise_load_synchronizer);
  }
#if defined(USE_NPU) || defined(USE_MUSA)
  if (params.parallel.layer_synchronizer) {
    py_sync = py::cast(params.parallel.layer_synchronizer);
  }
#endif

  py::object expert_load_data = optional_tensor(params.expert.expert_load_data);
  py::object eplb_decode_token_mask =
      optional_tensor(params.expert.eplb_decode_token_mask);

  // LoRA routing for Python-impl models: per-sequence adapter ids and their
  // q lengths. Empty when the batch is pure base (or LoRA is off).
  py::object py_adapter_ids = py::none();
  py::object py_q_seq_lens = py::none();
  if (!params.adapter_ids.empty()) {
    py::list adapter_ids;
    py::list q_seq_lens;
    for (size_t i = 0; i < params.adapter_ids.size(); ++i) {
      adapter_ids.append(py::int_(params.adapter_ids[i]));
      q_seq_lens.append(
          py::int_(params.get_q_seq_len(static_cast<int32_t>(i))));
    }
    py_adapter_ids = adapter_ids;
    py_q_seq_lens = q_seq_lens;
  }
  py::dict execution_kwargs;
  if (params.weight_forward_context) {
    py_causal_lm_->rebind_streamed_weights_for_forward(
        *params.weight_forward_context);
    execution_kwargs["weight_stream_synchronizer"] =
        py::cast(std::static_pointer_cast<WeightStreamSynchronizer>(
            params.weight_forward_context));
  }
  if (params.prefill_layerwise_context) {
    if (!prefill_slots_bound_) {
      py::list slot_caches_py;
      for (const auto& kv : params.prefill_layerwise_context->slot_caches()) {
        slot_caches_py.append(make_py_layer_cache_tuple(kv));
      }
      py_executor_.attr("bind_physical_kv_slots")(slot_caches_py);
      prefill_slots_bound_ = true;
    }
    py_executor_.attr("rebind_layer_kv_caches")(
        params.prefill_layerwise_context->layer_slots());
  }
  const auto& sequence_ids = params.execution_batch.sequence_instance_ids;
  if (decode_host_kv_blocks_ > 0 && !sequence_ids.empty()) {
    execution_kwargs["dsa_offload_sequence_ids"] = py::cast(sequence_ids);
  }
  auto make_layout_dict = [](const PcpHiddenLayout& layout) {
    py::dict d;
    d["kind"] = layout.is_sharded() ? "SHARDED" : "FULL";
    d["global_rows"] = layout.global_rows;
    d["row_offsets"] = py::cast(layout.row_offsets);
    return d;
  };
  if (params.parallel.pcp_step_info.has_value()) {
    const auto& info = *params.parallel.pcp_step_info;
    py::dict py_info;
    py_info["allow_skip_gather"] = info.allow_skip_gather;
    py_info["defer_state_sync"] = info.defer_state_sync;
    py_info["is_final_prefill_chunk"] = info.is_final_prefill_chunk;
    py_info["selected_token_idxes"] = py::cast(info.selected_token_idxes_host);
    py_info["input_embedding_layout"] =
        make_layout_dict(info.input_embedding_layout);
    execution_kwargs["pcp_step_info"] = std::move(py_info);
  } else if (Platform::is_musa() && py_causal_lm_->cp_size() > 1 &&
             !params.meta.is_graph_warmup) {
    const auto& extra_token_ids = params.embedding.extra_token_ids;
    const bool all_final =
        params.meta.num_sequences > 0 &&
        extra_token_ids.size() ==
            static_cast<size_t>(params.meta.num_sequences) &&
        std::all_of(extra_token_ids.begin(),
                    extra_token_ids.end(),
                    [](int32_t token_id) { return token_id == -1; });
    py::dict py_info;
    py_info["allow_skip_gather"] = false;
    py_info["defer_state_sync"] = false;
    py_info["is_final_prefill_chunk"] = all_final;
    py_info["selected_token_idxes"] = py::list();
    py_info["input_embedding_layout"] = make_layout_dict(PcpHiddenLayout{});
    execution_kwargs["pcp_step_info"] = std::move(py_info);
  }
  py::object py_output = py_executor_.attr("execute")(
      execution_tokens,
      positions_arg,
      py_metadata,
      input_embedding,
      py_sync,
      expert_load_data,
      eplb_decode_token_mask,
      params.meta.is_graph_warmup,
      py_input_batch_metadata,
      py_load_sync,
      params.parallel.layers_per_event,
      params.parallel.draft_load_event_index,
      multimodal_inputs,
      py::arg("sampling_input") = sampling_input,
      py::arg("mtp_draft_step") = params.meta.mtp_draft_step,
      py::arg("adapter_ids") = py_adapter_ids,
      py::arg("q_seq_lens") = py_q_seq_lens,
      **execution_kwargs);
#if defined(USE_MUSA)
  if (ModelConfig::is_python_v2_model_impl(
          ModelConfig::get_instance().model_impl())) {
    if (util::is_deepseek_v41_dspark_model_type(args_.model_type())) {
      LOG_FIRST_N(INFO, 1) << "DSV41_PURE_PYTHON_STAGE stage=draft_proposal";
    } else if (util::is_deepseek_v41_model_type(args_.model_type())) {
      if (params.has_verification_queries()) {
        LOG_FIRST_N(INFO, 1) << "DSV41_PURE_PYTHON_STAGE stage=target_verify";
      } else if (attn_metadata->is_prefill ||
                 attn_metadata->is_chunked_prefill) {
        LOG_FIRST_N(INFO, 1) << "DSV41_PURE_PYTHON_STAGE stage=target_prefill";
        if (!multimodal_inputs.is_none()) {
          LOG_FIRST_N(INFO, 1) << "DSV41_PURE_PYTHON_STAGE stage=target_vision";
        }
      }
    }
  }
#endif
  if (local_weight_forward) {
    local_weight_forward->finish(true);
  }
  retire_weight_forward.dismiss();
  if (py::isinstance(py_output, py_model_output_type_)) {
    ModelOutput output;
    auto tensor = [&](const char* name) {
      py::object value = py_output.attr(name);
      return value.is_none() ? torch::Tensor() : value.cast<torch::Tensor>();
    };
    output.hidden_states = tensor("hidden_states");
    output.residual = tensor("residual");
    output.aux_hidden_states = tensor("aux_hidden_states");
    output.aux_hidden_restore_index = tensor("aux_hidden_restore_index");
    if (py::hasattr(py_output, "precomputed_greedy_tokens")) {
      output.precomputed_greedy_tokens = tensor("precomputed_greedy_tokens");
    }
    if (py::hasattr(py_output, "verified_next_tokens")) {
      output.verified_next_tokens = tensor("verified_next_tokens");
    }
    if (py::hasattr(py_output, "verified_embeddings")) {
      output.verified_embeddings = tensor("verified_embeddings");
    }
    if (py::hasattr(py_output, "verified_logprobs")) {
      output.verified_logprobs = tensor("verified_logprobs");
    }
    if (py::hasattr(py_output, "verified_top_logprobs")) {
      output.verified_top_logprobs = tensor("verified_top_logprobs");
    }
    if (py::hasattr(py_output, "verified_top_tokens")) {
      output.verified_top_tokens = tensor("verified_top_tokens");
    }
    const bool has_verified_aux = output.verified_embeddings.defined() ||
                                  output.verified_logprobs.defined() ||
                                  output.verified_top_logprobs.defined() ||
                                  output.verified_top_tokens.defined();
    CHECK(!has_verified_aux || output.verified_next_tokens.defined())
        << "verified_* auxiliary outputs require verified_next_tokens.";
    CHECK_EQ(output.verified_top_logprobs.defined(),
             output.verified_top_tokens.defined())
        << "verified_top_logprobs and verified_top_tokens must be paired.";
    if (output.verified_next_tokens.defined()) {
      CHECK(output.verified_next_tokens.is_cpu() &&
            output.verified_next_tokens.dim() == 2 &&
            output.verified_next_tokens.scalar_type() == torch::kInt64)
          << "verified_next_tokens must be a 2-D CPU int64 tensor.";
      output.verified_next_tokens = output.verified_next_tokens.contiguous();
    }
    output.draft_token_ids = tensor(/*name=*/"draft_token_ids");
    output.draft_logits = tensor(/*name=*/"draft_logits");
    if (py::hasattr(py_output, "draft_verify_positions")) {
      output.draft_verify_positions = tensor("draft_verify_positions");
      if (output.draft_verify_positions.defined()) {
        CHECK(output.draft_verify_positions.dim() == 1 &&
              (output.draft_verify_positions.scalar_type() == torch::kInt32 ||
               output.draft_verify_positions.scalar_type() == torch::kInt64))
            << "draft_verify_positions must be a 1-D integer tensor.";
        output.draft_verify_positions =
            output.draft_verify_positions.contiguous();
      }
    }
    if (py::hasattr(py_output, "draft_tree_verify")) {
      py::object tree_verify = py_output.attr("draft_tree_verify");
      if (!tree_verify.is_none()) {
        output.draft_tree_verify = tree_verify.cast<bool>();
      }
    }
    output.draft_confidence_probs = tensor("draft_confidence_probs");
    if (py::hasattr(py_output, "hidden_layout")) {
      py::object py_layout = py_output.attr("hidden_layout");
      if (!py_layout.is_none()) {
        const std::string kind = py_layout.attr("kind").cast<std::string>();
        if (kind == "SHARDED") {
          output.hidden_layout.kind = PcpHiddenLayoutKind::SHARDED;
          output.hidden_layout.global_rows =
              py_layout.attr("global_rows").cast<int64_t>();
          output.hidden_layout.row_offsets =
              py_layout.attr("row_offsets").cast<std::vector<int64_t>>();
        }
      }
    }
    return output;
  }
  if (py::isinstance<py::tuple>(py_output)) {
    py::tuple output = py_output.cast<py::tuple>();
    CHECK_EQ(output.size(), 2) << "Python model tuple output must be "
                                  "(hidden_states, aux_hidden_states)";
    return ModelOutput(output[0].cast<torch::Tensor>(),
                       torch::Tensor(),
                       output[1].cast<torch::Tensor>());
  }
  return ModelOutput(py_output.cast<torch::Tensor>());
}

}  // namespace xllm
