/* Copyright 2025-2026 The xLLM Authors.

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

#include "core/runtime/vlm_executor_impl.h"

#include <glog/logging.h>

#include "common/metrics.h"
#include "core/framework/config/execution_config.h"
#include "core/platform/platform.h"
#include "core/runtime/base_executor_impl.h"
#include "core/util/timer.h"
#include "core/util/utils.h"
#include <torch_musa/csrc/core/MUSAStream.h>

namespace xllm {

VlmExecutorImpl::VlmExecutorImpl(CausalLM* model,
                                 const ModelArgs& args,
                                 const torch::Device& device,
                                 const runtime::Options& options)
    : model_(dynamic_cast<CausalVLM*>(model)),
      args_(args),
      device_(device),
      options_(options),
      encoder_executor_(
          (options.enable_disagg_pd() && !options.enable_pd_ooc() &&
           options.instance_role() == InstanceRole::DECODE)
              ? 0
              : options.max_encoder_cache_size() * 1024 * 1024) {
  CHECK(model != nullptr);
  if (::xllm::ExecutionConfig::get_instance().enable_graph()) {
    llm_executor_ = ExecutorImplFactory::get_instance().create_executor_impl(
        model, args, device, options, Platform::type_str());
  } else if (model_ == nullptr) {
    llm_executor_ =
        std::make_unique<BaseExecutorImpl>(model, args, device, options);
  }
}

void VlmExecutorImpl::set_dp_process_group(ProcessGroup* group) {
  if (llm_executor_) {
    llm_executor_->set_dp_process_group(group);
  }
}

void VlmExecutorImpl::set_model_parallel_groups(ProcessGroup* tp_group,
                                                ProcessGroup* cp_group) {
  if (llm_executor_) {
    llm_executor_->set_model_parallel_groups(tp_group, cp_group);
  }
}

ForwardInput VlmExecutorImpl::prepare_inputs(Batch& batch) {
  return batch.prepare_forward_input(
      options_.num_decoding_tokens(), 0, args_, options_.cp_size());
}

MMDict VlmExecutorImpl::encode(const ModelInputParams& params) {
  CHECK(model_ != nullptr) << "A language-only model cannot encode images";
  return model_->encode(params);
}

ModelOutput VlmExecutorImpl::run(const torch::Tensor& tokens,
                                 const torch::Tensor& positions,
                                 std::vector<KVCache>& kv_caches,
                                 const ModelInputParams& params) {
  torch::NoGradGuard no_grad;
  auto& mm_data = params.multimodal.mm_data;
  // MTP draft models inherit the VLM runtime options but are CausalLMs.
  // Select their language executor before any CausalVLM-only operation.
  if (model_ == nullptr) {
    CHECK(!mm_data.valid())
        << "A language-only draft received unprocessed multimodal data";
    const torch::Tensor draft_positions =
        (params.meta.batch_forward_type.is_decode() ||
         params.meta.batch_forward_type.is_empty() || params.is_spec_verify)
            ? collapse_mrope_decode_positions(positions)
            : positions;
    return llm_executor_->run(tokens, draft_positions, kv_caches, params);
  }

  // Pure decode, speculative target verification (which uses CHUNKED_PREFILL
  // forward type with is_spec_verify=true), and empty DP shards carry no
  // multimodal data. Their mRoPE positions degenerate to identical rows, so
  // they collapse to the 1-D vector ordinary rope and the graph's 1-D
  // persistent positions buffer expect. We forward raw tokens instead of a
  // host-computed embedding: the language model runs embed_tokens itself
  // (identical to get_input_embeddings for a plain token lookup), and under
  // graph mode it does so on the persistent token buffer, keeping the captured
  // input address stable across double-buffered slots (a fresh host embedding
  // tensor would be reallocated every step and make graph replay read a stale
  // buffer or disable DecodeGraph).
  if ((params.meta.batch_forward_type.is_decode() ||
       params.meta.batch_forward_type.is_empty() || params.is_spec_verify) &&
      !mm_data.valid()) {
    const torch::Tensor decode_positions =
        collapse_mrope_decode_positions(positions);
    if (llm_executor_) {
      return llm_executor_->run(tokens, decode_positions, kv_caches, params);
    }
    COUNTER_INC(num_model_execution_total_eager);
    return model_->forward(tokens, decode_positions, kv_caches, params);
  }

  // Prefill / multimodal step: resolve encoder embeddings on the host (needed
  // to merge vision tokens into the token stream) and keep the real
  // [3, num_tokens] mRoPE rows. Under graph mode the executor demotes this
  // non-decode batch to eager forward.
  static const bool vlm_prof = (std::getenv("XLLM_VLM_STAGE_PROFILE") != nullptr && std::getenv("XLLM_VLM_STAGE_PROFILE")[0] == '1');
  auto sync_if = [&]() { if (vlm_prof) c10::musa::getCurrentMUSAStream().synchronize(); };
  Timer prof_t;
  if (vlm_prof) { sync_if(); prof_t.reset(); }
  encoder_executor_.prepare(params, [this](const ModelInputParams& inputs) {
    return encode(inputs);
  });
  double prof_enc_ms = 0.0, prof_emb_ms = 0.0, prof_fwd_ms = 0.0;
  if (vlm_prof) { sync_if(); prof_enc_ms = prof_t.elapsed_milliseconds(); prof_t.reset(); }

  params.embedding.input_embedding =
      model_->get_input_embeddings(tokens, params);
  if (vlm_prof) { sync_if(); prof_emb_ms = prof_t.elapsed_milliseconds(); prof_t.reset(); }

  ModelOutput out;
  if (llm_executor_) {
    out = llm_executor_->run(tokens, positions, kv_caches, params);
  } else {
    COUNTER_INC(num_model_execution_total_eager);
    out = model_->forward(tokens, positions, kv_caches, params);
  }
  if (vlm_prof) {
    sync_if();
    prof_fwd_ms = prof_t.elapsed_milliseconds();
    LOG_FIRST_N(INFO, 60) << "VLM_PROF_EXEC toks=" << tokens.numel()
                          << " mm_valid=" << mm_data.valid()
                          << " enc_ms=" << prof_enc_ms
                          << " emb_ms=" << prof_emb_ms
                          << " fwd_ms=" << prof_fwd_ms;
  }
  return out;
}

void VlmExecutorImpl::prepare_graph_input(const torch::Tensor& tokens,
                                          const torch::Tensor& positions,
                                          std::vector<KVCache>& kv_caches,
                                          const ModelInputParams& params) {
  // Decode-only double-buffer graph prewarm. Delegate to the inner graph
  // executor built in enable_graph mode; multimodal prefill steps never reach
  // here because the worker gates this on decode-phase input params.
  if (llm_executor_) {
    // Prewarm only runs on decode batches, so match the 1-D positions the
    // graph's persistent buffer captures and replays; the worker otherwise
    // hands us the raw [3, num_tokens] mRoPE rows.
    llm_executor_->prepare_graph_input(
        tokens, collapse_mrope_decode_positions(positions), kv_caches, params);
  }
}

torch::Tensor VlmExecutorImpl::collapse_mrope_decode_positions(
    const torch::Tensor& positions) const {
  // mRoPE builds positions as [3, num_tokens]; on decode the three rows are
  // identical, so row 0 is the 1-D position vector ordinary rope and the
  // graph's persistent buffer expect. Guard on the 2-D shape so already-1-D
  // (non-mRoPE) positions pass through untouched.
  if (args_.rope_scaling_rope_type() == "mrope" && positions.dim() == 2) {
    return positions[0].contiguous();
  }
  return positions;
}

}  // namespace xllm
