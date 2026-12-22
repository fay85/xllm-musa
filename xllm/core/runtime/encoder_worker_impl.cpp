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

#include <algorithm>
#include <utility>
#include <vector>

#include "core/common/device_monitor.h"
#include "core/common/metrics.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/embedding_transfer/encoder_host_cache.h"
#include "core/framework/kv_cache/host_cache_plan.h"
#include "core/framework/kv_cache_transfer/mooncake_store_backend.h"
#include "core/framework/model/causal_vlm.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/framework/observability/encoder_trace.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/util/scope_guard.h"
#include "core/util/timer.h"
#include "models/model_registry.h"

namespace xllm {

EncoderWorkerImpl::EncoderWorkerImpl(const ParallelArgs& parallel_args,
                                     const torch::Device& device,
                                     const runtime::Options& options)
    : WorkerImpl(parallel_args, device, options) {
  // Every forward is synchronous, even when the worker runs without Master.
  options_.enable_schedule_overlap(false);
}

EncoderWorkerImpl::~EncoderWorkerImpl() = default;

bool EncoderWorkerImpl::init_model(ModelContext& context) {
  CHECK(model_ == nullptr) << "Model is already initialized.";
  context.set_encoder_embedding_mode(true);
  model_ = create_vlm_model(context);
  CHECK(model_ != nullptr) << "Failed to create model.";
  if (!model_->cache_multimodal_embeddings()) {
    options_.max_encoder_cache_size(0);
  }
  return true;
}

bool EncoderWorkerImpl::init_model(const std::string& model_weights_path,
                                   int32_t random_seed,
                                   MasterStatus master_status) {
  if (!WorkerImpl::init_model(model_weights_path, random_seed, master_status)) {
    return false;
  }
  const bool use_host_cache = options_.max_host_memory_utilization() > 0.0 &&
                              model_->cache_multimodal_embeddings();
  encoder_device_budget_bytes_ =
      std::max<int64_t>(0, device_cache_budget_bytes());
  const int64_t configured_send_pool_bytes =
      options_.embedding_send_pool_size() * kBytesPerMiB;
  embedding_send_pool_capacity_bytes_ = configured_send_pool_bytes > 0
                                            ? configured_send_pool_bytes
                                            : encoder_device_budget_bytes_ / 2;
  int64_t local_encoder_cache_bytes = encoder_device_budget_bytes_;
  if (driver_) {
    local_encoder_cache_bytes -= embedding_send_pool_capacity_bytes_;
  }
  local_encoder_cache_bytes = std::max<int64_t>(0, local_encoder_cache_bytes);
  if (options_.max_encoder_cache_size() == 0) {
    local_encoder_cache_bytes = 0;
  } else if (options_.max_encoder_cache_size() > 0) {
    local_encoder_cache_bytes =
        std::min(local_encoder_cache_bytes, options_.encoder_cache_bytes());
  }
  CHECK_GT(parallel_args_.dp_size(), 0);
  const int32_t encoder_group_size =
      parallel_args_.world_size() / parallel_args_.dp_size();
  if (encoder_group_size > 1) {
    ProcessGroup* cache_group = parallel_args_.tp_cp_group_;
    CHECK(cache_group != nullptr)
        << "Independent E cache sizing requires a TP x CP process group.";
    auto cache_budget = torch::full({1},
                                    local_encoder_cache_bytes,
                                    torch::TensorOptions()
                                        .dtype(torch::kInt64)
                                        .device(cache_group->device()));
    cache_group->allreduce(cache_budget, c10d::ReduceOp::MIN);
    encoder_cache_bytes_ = cache_budget.cpu().item<int64_t>();
  } else {
    encoder_cache_bytes_ = local_encoder_cache_bytes;
  }
  encoder_executor_ = EncoderExecutor(
      encoder_cache_bytes_, /*single_rank=*/parallel_args_.world_size() == 1);
  report_encoder_cache_init(parallel_args_.rank(),
                            /*independent=*/true,
                            encoder_cache_bytes_,
                            use_host_cache,
                            options_.cache_store_enabled());
  if (driver_ && use_host_cache) {
    const size_t page_size = host_page_size();
    const size_t base_bytes = options_.cache_store_enabled()
                                  ? EncoderHostCache::min_bytes() + page_size
                                  : 0;
    const HostCacheBudget budget =
        plan_host_cache_budget(options_.max_host_memory_utilization(),
                               options_.store_memory_utilization(),
                               base_bytes);
    const size_t encoder_bytes =
        budget.payload_bytes > page_size
            ? (budget.payload_bytes - page_size) / page_size * page_size
            : 0;
    if (encoder_bytes < EncoderHostCache::min_bytes()) {
      LOG(WARNING)
          << "Insufficient Host budget for Encoder Cache; using HBM only.";
    } else {
      encoder_host_cache_ = std::make_unique<EncoderHostCache>(
          options_.model_id() + ":" +
              options_.master_node_addr().value_or("local") + ":encoder",
          options_.model_id() + ":" + c10::toString(dtype_),
          /*local_rank=*/0,
          /*local_world_size=*/1,
          encoder_bytes);
      if (options_.cache_store_enabled()) {
        CHECK(encoder_host_cache_->init_store(
            {.localhost_name = options_.store_local_hostname(),
             .protocol = options_.store_protocol(),
             .rdma_devices = options_.store_rdma_devices(),
             .metadata_server = options_.store_metadata_server(),
             .master_server_address = options_.store_master_server_address(),
             .global_segment_size = budget.store_bytes}));
      }
      encoder_host_cache_->report_capacity(parallel_args_.rank(),
                                           budget.store_bytes,
                                           /*owner=*/true,
                                           options_.store_protocol());
    }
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
  auto [delivery, cache_bytes] = EmbeddingDeliveryManager::create(
      device_.unwrap(),
      options_,
      static_cast<size_t>(MultimodalConfig::get_instance()
                              .embedding_delivery_max_inflight_deliveries()),
      encoder_cache_bytes_,
      embedding_send_pool_capacity_bytes_,
      encoder_device_budget_bytes_);
  if (delivery) {
    CHECK_EQ(cache_bytes, encoder_cache_bytes_);
  }
  embedding_delivery_ = std::move(delivery);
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

folly::SemiFuture<std::vector<EmbeddingDeliveryAcceptance>>
EncoderWorkerImpl::accept_embedding_deliveries_async(
    std::vector<EmbeddingDeliveryPlan> plans) {
  auto* delivery = embedding_delivery();
  if (delivery == nullptr) {
    return WorkerImpl::accept_embedding_deliveries_async(std::move(plans));
  }
  auto promise = std::make_shared<
      folly::Promise<std::vector<EmbeddingDeliveryAcceptance>>>();
  auto future = promise->getSemiFuture();
  delivery->accept_batch(
      std::move(plans),
      [promise](std::vector<EmbeddingDeliveryAcceptance> results) {
        promise->setValue(std::move(results));
      });
  return future;
}

bool EncoderWorkerImpl::cancel_embedding_request(const std::string& uid) {
  EmbeddingDeliveryManager* delivery = embedding_delivery();
  return delivery != nullptr && delivery->cancel_embedding_request(uid);
}

void EncoderWorkerImpl::prepare_work_before_execute(
    const ForwardInput& input,
    ForwardInput& processed_input) {
  // Keep media tensors on the host until step moves them to the device.
  if (input.runtime_.input_host_buffer_has_layout) {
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
  CHECK(input.runtime_.metadata_ready_event == nullptr ||
        input.runtime_.metadata_ready_event->synchronize());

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
  gathered.multimodal.encoder_metrics_owner = driver_;
  gathered.multimodal.encoder_rank = parallel_args_.rank();
  gathered.multimodal.independent_encoder = true;
  gathered.multimodal.encoder_host_cache = encoder_host_cache_.get();
  gathered.multimodal.encoder_device = driver_ ? &device_.unwrap() : nullptr;
  gathered.multimodal.encoder_driver_only =
      options_.max_host_memory_utilization() > 0.0 &&
      model_->cache_multimodal_embeddings();
  gathered.multimodal.encoder_group = parallel_args_.tp_cp_group_;
  gathered.multimodal.encoder_embedding_dim =
      embedding_dim(context_.get_model_args()).value_or(0);
  ModelInputParams inputs;
  MMDict host_cold;
  std::vector<torch::Tensor> embeddings;
  const auto wait_for_production = [&] {
    CHECK_EQ(compute_stream_->synchronize(), 0)
        << "Encoder completion is unknown";
  };
  ScopeGuard complete(wait_for_production);
  auto* model = static_cast<CausalVLM*>(model_.get());
  gathered.meta.num_sequences = static_cast<int32_t>(mm_inputs.size());
  encoder_executor_.encode(gathered, [&](const ModelInputParams& params) {
    host_cold = params.multimodal.mm_data.data();
    if (host_cold.empty()) {
      return MMDict{};
    }
    inputs = params;
    // The gathered tensors contain only misses. Do not upload the raw media
    // of cached items through the per-item device conversion either.
    for (auto& entry : inputs.multimodal.mm_data.mm_data_vec()) {
      std::erase_if(entry.items<MMItemVec>(),
                    [](const MMDataItem& item) { return item.is_embedded(); });
    }
    // Drop per-item raw inputs already consolidated into mm_data.data_ so
    // mm_data.to(device) transfers each tensor at most once.
    DropGatheredInputsVisitor drop_gathered(host_cold);
    CHECK(inputs.multimodal.mm_data.foreach (drop_gathered));
    inputs.multimodal.mm_data.to(device_.unwrap());
    return model->encode(inputs);
  });
  auto& mm_data = gathered.multimodal.mm_data;
  // Staging keeps the actual H2D sources alive until the producer completes.
  mm_data.replace(std::move(host_cold));

  if (!driver_) {
    // Non-driver ranks only take part in the encoder collectives.
    wait_for_production();
    complete.dismiss();
    return output;
  }

  embeddings.reserve(mm_inputs.size());
  for (const MMData& mm_output : mm_data.mm_data_vec()) {
    const MMDataItem& item = mm_output.items<MMItemVec>().front();
    auto tensor = item.get<torch::Tensor>(get_embedding_key(item.type()));
    CHECK(tensor && tensor->defined());
    if (tensor->device() != device_.unwrap()) {
      *tensor = tensor->to(device_.unwrap(), /*non_blocking=*/false);
    }
    embeddings.emplace_back(std::move(*tensor));
  }

  auto* delivery = embedding_delivery();
  CHECK(delivery);
  auto producer_event = compute_stream_->record_event();
  const bool producer_pending = producer_event != nullptr;
  if (!producer_pending) {
    wait_for_production();
  }
  std::vector<std::shared_ptr<proto::EncoderDeliveryTrace>> reports;
  for (const auto& bytes : gathered.multimodal.encoder_traces) {
    proto::EncoderWorkerTrace worker;
    if (!worker.ParseFromString(bytes) || !worker.has_sequence_slot() ||
        worker.sequence_slot() >= mm_inputs.size()) {
      continue;
    }
    if (reports.empty()) {
      reports.resize(mm_inputs.size());
    }
    const size_t slot = worker.sequence_slot();
    const auto& trace =
        mm_inputs[slot].items<MMItemVec>().front().state().trace;
    auto report = std::make_shared<proto::EncoderDeliveryTrace>();
    if (trace.attempt) {
      report->set_attempt_seq(*trace.attempt);
    }
    report->set_executor_us(worker.executor_us());
    if (worker.decisions_size() == 1) {
      *report->mutable_decision() = std::move(*worker.mutable_decisions(0));
    } else if (trace.level >= 2) {
      report->set_partial(true);
    }
    reports[slot] = std::move(report);
  }
  auto stage = delivery->stage_and_publish(std::move(delivery_ids),
                                           embeddings,
                                           mm_data,
                                           inputs.multimodal.mm_data,
                                           std::move(producer_event),
                                           reports);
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
