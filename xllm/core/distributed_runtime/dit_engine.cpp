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

#include "dit_engine.h"

#include <glog/logging.h>
#include <sys/sysinfo.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "common/device_monitor.h"
#include "core/common/global_flags.h"
#include "core/common/metrics.h"
#include "core/distributed_runtime/engine_utils.h"
#include "core/distributed_runtime/master.h"
#include "core/framework/config/execution_config.h"
#include "core/platform/device.h"
#include "core/util/model_config_utils.h"
#include "framework/lora/dit_lora_runtime.h"
#include "framework/lora/lora_metrics.h"
#include "framework/lora/lora_runtime.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/parallel_state/parallel_state.h"
#include "runtime/forward_shared_memory_manager.h"
#include "runtime/worker.h"
#include "util/env_var.h"
#include "util/timer.h"

namespace xllm {
DiTEngine::DiTEngine(const runtime::Options& options,
                     std::shared_ptr<DistManager> dist_manager)
    : options_(options), dist_manager_(dist_manager) {
  auto master_node_addr = options.master_node_addr().value_or("");
  CHECK(!master_node_addr.empty())
      << " DIT need to set master node addr, Please set --master_node_addr.";

  if (options_.enable_offline_inference() && options_.enable_lora()) {
    if (options_.model_id().empty()) {
      throw std::invalid_argument("Offline DiT LoRA requires a model ID");
    }
    LoRARuntime& lora_runtime = LoRARuntime::instance();
    if (lora_runtime.enabled()) {
      throw std::invalid_argument("Offline DiT LoRA requires a fresh process");
    }
    lora_runtime.init(LoRAConfig::from_options(options_));
  }

  const auto& devices = options_.devices();
  // initialize device monitor
  DeviceMonitor::get_instance().initialize(devices);
  CHECK_GT(devices.size(), 0) << "At least one device is required";

  CHECK(!devices[0].is_cpu()) << "CPU device is not supported";
  const auto device_type = devices[0].type();
  for (size_t i = 0; i < devices.size(); ++i) {
    CHECK(devices[i].type() == device_type)
        << "All devices should be the same type";

#if defined(USE_NPU)
    FLAGS_enable_atb_comm_multiprocess =
        options.enable_offline_inference() || (options.nnodes() > 1);
#endif
  }

  args_.model_type() = util::get_model_type(options_.model_path(), "dit");
  rpc_body_limit_.emplace(args_.model_type());

  // setup all workers and create worker clients in nnode_rank=0 engine side.
  setup_workers(options);
  worker_clients_num_ = worker_clients_.size();

  // init thread pool
  threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/16,
      /*cpu_binding=*/false,
      /*pool_name=*/"DiTEngine.forward_input");
}

void DiTEngine::setup_workers(const runtime::Options& options) {
  if (!dist_manager_) {
    dist_manager_ = std::make_shared<DistManager>(options);
  }
  worker_clients_ = dist_manager_->get_worker_clients();
}

bool DiTEngine::init() {
  if (!init_model()) {
    LOG(ERROR) << "Failed to init model from: " << options_.model_path();
    return false;
  }
  return true;
}

bool DiTEngine::init_model() {
  std::vector<LoRARequest> adapters;
  if (options_.enable_lora()) {
    adapters = dit::DiTLoRARuntime::register_adapters(
        LoRAConfig::from_options(options_),
        options_.model_id(),
        LoRARuntime::instance().registry());
  }
  const std::string& model_path = options_.model_path();

  // init model for each worker in parallel
  // multiple workers, call async init
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_num_);
  for (auto& worker : worker_clients_) {
    futures.push_back(worker->init_model_async(
        model_path,
        ::xllm::ExecutionConfig::get_instance().random_seed(),
        MasterStatus::WAKEUP));
  }

  // wait for all futures to complete
  auto results = folly::collectAll(futures).get();
  LOG(INFO) << "All workers completed model initialization.";
  for (const auto& result : results) {
    if (!result.value()) {
      return false;
    }
  }

  for (const LoRARequest& adapter : adapters) {
    LoRAMetrics::instance().set_state(adapter.lora_int_id, /*state=*/1);
  }
  LOG(INFO) << "All workers successfully initialized the model.";
  return true;
}

// TODO : change to ForwardOutput?
DiTForwardOutput DiTEngine::step(std::vector<DiTBatch>& batches) {
  if (worker_clients_.empty() || batches.empty()) {
    // empty worker or batch, return
    return {};
  }

  Timer timer;
  ForwardInput forward_input;
  forward_input.input_params.dit_forward_input.emplace(
      batches[0].prepare_forward_input());
  COUNTER_ADD(prepare_input_latency_seconds, timer.elapsed_seconds());

  const uint64_t input_limit = forward_input_limit();
  const uint64_t input_size =
      ForwardSharedMemoryManager::input_size(forward_input);
  if (input_size > input_limit) {
    if (batches[0].size() > 1) {
      LOG(WARNING) << "DiT combined batch (" << batches[0].size()
                   << " requests) exceeds transport capacity: input_bytes="
                   << input_size << " capacity_bytes=" << input_limit
                   << "; splitting into single-request sub-batches";
      for (const auto& request : batches[0].requests()) {
        std::vector<DiTBatch> single_batch(1);
        single_batch[0].add(request);
        step(single_batch);
      }
      return {};
    }
    LOG(WARNING) << "DiT forward input exceeds transport capacity: input_bytes="
                 << input_size << " capacity_bytes=" << input_limit
                 << " excess_bytes=" << (input_size - input_limit);
    DiTForwardOutput output;
    output.error_status =
        Status(StatusCode::RESOURCE_EXHAUSTED,
               "DiT forward input requires " + std::to_string(input_size) +
                   " bytes, exceeding worker transport limit (" +
                   std::to_string(input_limit) +
                   " bytes); reduce input size or increase "
                   "max_body_size/input_shm_size",
               FailureReason::INVALID_PARAMETER);
    batches[0].process_forward_output(output);
    COUNTER_ADD(engine_latency_seconds, timer.elapsed_seconds());
    return output;
  }

  std::vector<folly::SemiFuture<std::optional<RawForwardOutput>>> futures;
  futures.reserve(worker_clients_num_);

  for (auto worker_rank = 0; worker_rank < worker_clients_num_; ++worker_rank) {
    futures.emplace_back(
        worker_clients_[worker_rank]->step_remote_async(forward_input));
  }

  // wait for the all future to complete
  auto results = folly::collectAll(futures).get();

  // return the result from the driver
  CHECK(results.front().hasValue()) << "DiT driver execution failed";
  auto forward_output = std::move(results.front().value());
  CHECK(forward_output.has_value()) << "DiT driver returned no output";
  DiTForwardOutput output = std::move(forward_output->dit_forward_output);
  batches[0].process_forward_output(output);
  COUNTER_ADD(engine_latency_seconds, timer.elapsed_seconds());
  return output;
}

uint64_t DiTEngine::forward_input_limit() const {
  uint64_t input_limit = std::numeric_limits<uint64_t>::max();
  for (const auto& worker : worker_clients_) {
    input_limit = std::min(input_limit, worker->forward_input_limit());
  }
  return input_limit;
}

uint64_t DiTEngine::forward_output_limit() const {
  if (worker_clients_.empty()) {
    return std::numeric_limits<uint64_t>::max();
  }
  return worker_clients_.front()->forward_output_limit();
}

std::vector<int64_t> DiTEngine::get_active_activation_memory() const {
  return collect_active_activation_memory(worker_clients_);
}
}  // namespace xllm
