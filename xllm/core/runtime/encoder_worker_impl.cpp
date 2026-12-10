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

#include "core/runtime/encoder_worker_impl.h"

#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>

#include <utility>
#include <vector>

#include "core/common/constants.h"
#include "core/common/device_monitor.h"
#include "core/common/metrics.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/model/causal_vlm.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/util/scope_guard.h"
#include "core/util/timer.h"
#include "models/model_registry.h"

namespace xllm {

EncoderWorkerImpl::EncoderWorkerImpl(const ParallelArgs& parallel_args,
                                     const torch::Device& device,
                                     const runtime::Options& options)
    : WorkerImpl(parallel_args, device, options) {
  const int64_t cache_bytes = options.max_encoder_cache_size() * kBytesPerMiB;
  if (cache_bytes > 0 && parallel_args.world_size() == 1) {
    encoder_cache_ = std::make_unique<EncoderCache>(cache_bytes);
  }
  // Every forward is synchronous, even when the worker runs without Master.
  options_.enable_schedule_overlap(false);
}

EncoderWorkerImpl::~EncoderWorkerImpl() = default;

bool EncoderWorkerImpl::init_model(ModelContext& context) {
  CHECK(model_ == nullptr) << "Model is already initialized.";
  context.set_encoder_embedding_mode(true);
  model_ = create_vlm_model(context);
  CHECK(model_ != nullptr) << "Failed to create model.";
  return true;
}

bool EncoderWorkerImpl::init_model(const std::string& model_weights_path,
                                   int32_t random_seed,
                                   MasterStatus master_status) {
  if (!WorkerImpl::init_model(model_weights_path, random_seed, master_status)) {
    return false;
  }
  // Encoders allocate no KV cache, which is the step that marks others READY.
  DeviceMonitor::get_instance().initialize({device_.unwrap()});
  status_ = Status::READY;
  return true;
}

bool EncoderWorkerImpl::init_embedding_resources() {
  std::lock_guard<std::mutex> lock(embedding_delivery_mutex_);
  if (!driver_ || embedding_delivery_stopping_) {
    return false;
  }
  if (embedding_delivery_) {
    return true;
  }
  const int64_t encoder_cache_mib =
      encoder_cache_ ? options_.max_encoder_cache_size() : 0;
  const int64_t max_inflight_deliveries =
      MultimodalConfig::get_instance()
          .embedding_delivery_max_inflight_deliveries();
  embedding_delivery_ = EmbeddingDeliveryManager::create(
      device_.unwrap(),
      options_,
      EmbeddingDeliveryManager::Options{
          .max_inflight_deliveries =
              static_cast<size_t>(max_inflight_deliveries),
          .encoder_cache_mib = encoder_cache_mib});
  return embedding_delivery_ != nullptr;
}

bool EncoderWorkerImpl::shutdown_embedding_resources() {
  EmbeddingDeliveryManager* delivery = nullptr;
  {
    std::lock_guard<std::mutex> lock(embedding_delivery_mutex_);
    embedding_delivery_stopping_ = true;
    delivery = embedding_delivery_.get();
  }
  return delivery == nullptr || delivery->shutdown(kEmbeddingShutdownTimeout);
}

EmbeddingDeliveryManager* EncoderWorkerImpl::embedding_delivery() {
  std::lock_guard<std::mutex> lock(embedding_delivery_mutex_);
  return embedding_delivery_.get();
}

folly::SemiFuture<EmbeddingDeliveryAcceptance>
EncoderWorkerImpl::accept_embedding_delivery_async(EmbeddingDeliveryPlan plan) {
  auto* delivery = embedding_delivery();
  if (delivery == nullptr) {
    return WorkerImpl::accept_embedding_delivery_async(std::move(plan));
  }
  auto promise =
      std::make_shared<folly::Promise<EmbeddingDeliveryAcceptance>>();
  auto future = promise->getSemiFuture();
  delivery->accept(std::move(plan),
                   [promise](EmbeddingDeliveryAcceptance result) {
                     promise->setValue(std::move(result));
                   });
  return future;
}

bool EncoderWorkerImpl::cancel_embedding_request(const std::string& uid,
                                                 int64_t deadline_unix_ms) {
  EmbeddingDeliveryManager* delivery = embedding_delivery();
  return delivery != nullptr &&
         delivery->cancel_embedding_request(uid, deadline_unix_ms);
}

void EncoderWorkerImpl::prepare_work_before_execute(
    const ForwardInput& input,
    ForwardInput& processed_input) {
  // Keep media tensors on the host until step moves them to the device.
  if (input.input_host_buffer_has_layout) {
    CHECK(detail::unpack_from_input_host_buffer(
        input,
        torch::Device(torch::kCPU),
        dtype_,
        processed_input,
        /*materialize_device_buffer=*/false));
    return;
  }
  processed_input = input;
}

std::optional<ForwardOutput> EncoderWorkerImpl::step(
    const ForwardInput& input) {
  torch::DeviceGuard device_guard(device_);
  c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
  Timer timer;
  CHECK(input.metadata_ready_event == nullptr ||
        input.metadata_ready_event->synchronize());

  const auto& mm_inputs = input.input_params.multimodal.mm_data.mm_data_vec();
  ForwardOutput output;
  if (mm_inputs.empty()) {
    return output;
  }
  const std::vector<std::string>& request_ids =
      input.input_params.embedding.request_ids;
  CHECK_EQ(request_ids.size(), mm_inputs.size())
      << "Encoder batch must carry one request id per multimodal item";
  // Delivery identities follow multimodal input order.
  std::vector<EmbeddingDeliveryIdentity> delivery_ids;
  if (driver_) {
    delivery_ids.reserve(mm_inputs.size());
  }
  for (size_t index = 0; index < mm_inputs.size(); ++index) {
    const auto& items = mm_inputs[index].items<MMItemVec>();
    CHECK_EQ(items.size(), 1u);
    CHECK(!request_ids[index].empty());
    const MMItemState& state = items.front().state();
    CHECK(state.mm_item_index())
        << "Encoder item is missing its request-local mm_item_index";
    if (driver_) {
      delivery_ids.emplace_back(
          EmbeddingDeliveryIdentity{.request_uid = request_ids[index],
                                    .mm_item_index = *state.mm_item_index(),
                                    .mm_hash = state.schedule_data().key});
    }
  }

  ModelInputParams gathered = input.input_params;
  const auto wait_for_production = [&] {
    CHECK_EQ(compute_stream_->synchronize(), 0)
        << "Encoder completion is unknown";
  };
  ScopeGuard finish_gather_on_error(wait_for_production);
  gathered.meta.num_sequences = static_cast<int32_t>(mm_inputs.size());
  auto& mm_data = gathered.multimodal.mm_data;
  std::vector<MMData> items_for_encode = std::move(mm_data).take_entries();
  for (MMData& mm_input : items_for_encode) {
    for (MMDataItem& item : mm_input.items<MMItemVec>()) {
      std::optional<torch::Tensor> cached =
          encoder_cache_ && item.type() != MMType::AUDIO
              ? encoder_cache_->lookup(item.state().schedule_data().key)
              : std::nullopt;
      if (cached) {
        item.mutable_data().insert_or_assign(get_embedding_key(item.type()),
                                             std::move(*cached));
      }
    }
  }

  mm_data.batch(std::move(items_for_encode), /*materialize_tensors=*/false);
  EncoderInputGatherVisitor gather;
  CHECK(mm_data.foreach (gather));
  CHECK(gather.finish(mm_data));
  auto* model = dynamic_cast<CausalVLM*>(model_.get());
  CHECK(model != nullptr);
  ModelInputParams inputs;
  MMDict model_outputs;
  std::vector<torch::Tensor> embeddings;
  // Finish device work before the inputs and outputs go out of scope on error.
  ScopeGuard complete(wait_for_production);
  finish_gather_on_error.dismiss();
  inputs = gathered.to(device_.unwrap());
  if (!gather.datas_.empty()) {
    model_outputs = model->encode(inputs);
  }
  EncoderOutputScatterVisitor scatter(model_outputs);
  auto& encoded = inputs.multimodal.mm_data;
  CHECK(encoded.foreach (scatter));
  CHECK(scatter.finish());

  if (!driver_) {
    // Non-driver ranks only take part in the encoder collectives.
    wait_for_production();
    complete.dismiss();
    return output;
  }

  embeddings.reserve(mm_inputs.size());
  for (const MMData& mm_output : encoded.mm_data_vec()) {
    for (const MMDataItem& item : mm_output.items<MMItemVec>()) {
      std::optional<torch::Tensor> tensor =
          item.get<torch::Tensor>(get_embedding_key(item.type()));
      CHECK(tensor && tensor->defined());
      // insert_read_only returns a cache hit injected above.
      std::optional<torch::Tensor> cached;
      if (encoder_cache_ && item.type() != MMType::AUDIO) {
        cached = encoder_cache_->insert_read_only(
            item.state().schedule_data().key, *tensor);
      }
      // Staging copies into contiguous storage and owns the source until done.
      embeddings.emplace_back(cached ? std::move(*cached) : std::move(*tensor));
    }
  }

  auto* delivery = embedding_delivery();
  CHECK(delivery);
  auto producer_event = compute_stream_->record_event();
  const bool producer_pending = producer_event != nullptr;
  if (!producer_pending) {
    wait_for_production();
  }
  auto stage = delivery->stage_and_publish(std::move(delivery_ids),
                                           embeddings,
                                           mm_data,
                                           encoded,
                                           std::move(producer_event));
  if (producer_pending && !stage.retains_producer_inputs) {
    wait_for_production();
  }
  complete.dismiss();
  output.encoder_results.reserve(stage.results.size());
  for (EncoderResult& result : stage.results) {
    output.encoder_results.emplace_back(std::move(result));
  }
  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());
  return output;
}

}  // namespace xllm
