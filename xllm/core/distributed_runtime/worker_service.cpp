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
#include "worker_service.h"

#include <brpc/closure_guard.h>
#include <brpc/controller.h>
#include <brpc/errno.pb.h>
#include <folly/executors/InlineExecutor.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <boost/algorithm/string.hpp>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/device_monitor.h"
#include "common/global_flags.h"
#include "common/metrics.h"
#include "common/types.h"
#include "core/distributed_runtime/comm_channel.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/embedding_transfer/embedding_transfer_codec.h"
#include "core/framework/kv_cache/prefill_layerwise_kv_cache.h"
#include "core/framework/kv_cache_transfer/host_transfer/transfer.h"
#include "core/framework/kv_cache_transfer/kv_transfer_completion.h"
#include "core/framework/speculative/metrics.h"
#include "core/runtime/forward_params.h"
#include "core/runtime/params_utils.h"
#include "framework/kv_cache/kv_cache_shape.h"
#include "framework/kv_cache_transfer/hierarchy_kv_cache_transfer.h"
#include "framework/kv_cache_transfer/kv_transfer_types.h"
#include "framework/kv_cache_transfer/prefetch_result.h"
#include "framework/model/model_input_params.h"
#include "framework/request/sequence.h"
#include "framework/sampling/sampling_params.h"
#include "util/env_var.h"
#include "util/timer.h"
#include "worker.pb.h"

namespace xllm {
namespace {
void append_encoder_traces(const std::vector<std::string>& reports,
                           proto::ForwardOutput* output) {
  for (const auto& bytes : reports) {
    proto::EncoderWorkerTrace report;
    if (report.ParseFromString(bytes)) {
      *output->add_encoder_traces() = std::move(report);
    }
  }
}

int32_t get_num_decode_seqs_for_schedule_overlap(const ForwardInput& input) {
  if (input.sampling_params.sample_idxes.defined()) {
    return static_cast<int32_t>(input.sampling_params.sample_idxes.size(0));
  }

  if (!input.runtime_.input_host_buffer_has_layout) {
    return 0;
  }

  ForwardInput unpacked_input;
  const bool unpacked = detail::unpack_from_input_host_buffer(
      input, torch::Device(torch::kCPU), unpacked_input);
  if (!unpacked || !unpacked_input.sampling_params.sample_idxes.defined()) {
    return 0;
  }
  return static_cast<int32_t>(
      unpacked_input.sampling_params.sample_idxes.size(0));
}

torch::Tensor clone_cpu_tensor_view(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return tensor;
  }
  CHECK(tensor.device().is_cpu()) << "expected a CPU tensor view";
  return tensor.contiguous().clone();
}

void stabilize_schedule_overlap_host_views(ForwardInput& input) {
  input.token_ids_host = clone_cpu_tensor_view(input.token_ids_host);
  input.positions_host = clone_cpu_tensor_view(input.positions_host);
  for (auto& entry : input.input_params.host_block_tables) {
    entry.table = clone_cpu_tensor_view(entry.table);
  }
  if (!input.input_params.host_block_tables.contains(BlockType::SWA) &&
      input.input_params.host_block_tables.contains(BlockType::KV)) {
    input.input_params.attention.host.block_tables =
        input.input_params.host_block_tables.at(BlockType::KV);
  } else {
    input.input_params.attention.host.block_tables =
        clone_cpu_tensor_view(input.input_params.attention.host.block_tables);
  }
}

void add_store_prefetch_tier_counter(
    bvar::MultiDimension<bvar::Adder<uint64_t>>& metric,
    const char* tier,
    uint64_t value) {
  bvar::Adder<uint64_t>* counter = metric.get_stats({tier});
  if (counter != nullptr) {
    *counter << value;
  }
}

int64_t prefetch_metric_value(uint64_t value) {
  return static_cast<int64_t>(std::min(
      value, static_cast<uint64_t>(std::numeric_limits<int64_t>::max())));
}

void record_store_prefetch_worker_metrics(const PrefetchWorkerStats& stats,
                                          bool valid,
                                          bool diagnostics_enabled) {
  MULTI_COUNTER_ADD(
      store_prefetch_worker_sessions_total, !valid ? "failed" : "completed", 1);
  COUNTER_ADD(store_prefetch_worker_requested_blocks_total,
              stats.requested_blocks);
  COUNTER_ADD(store_prefetch_worker_hit_blocks_total, stats.hit_blocks);
  HISTOGRAM_OBSERVE(store_prefetch_worker_hit_blocks_per_session,
                    prefetch_metric_value(stats.hit_blocks));
  if (stats.requested_blocks > 0) {
    const int64_t rate_basis_points = static_cast<int64_t>(
        static_cast<long double>(stats.hit_blocks) * 10000.0L /
        static_cast<long double>(stats.requested_blocks));
    HISTOGRAM_OBSERVE(store_prefetch_worker_block_hit_rate_basis_points,
                      rate_basis_points);
  }
  const std::array<std::pair<const char*, uint64_t>, 3> base_durations = {{
      {"queue_wait", stats.prefetch_queue_wait_us},
      {"get", stats.mooncake_get_us},
      {"total", stats.total_us},
  }};
  for (const auto& [stage, duration] : base_durations) {
    MULTI_HISTOGRAM_OBSERVE(store_prefetch_worker_latency_microseconds,
                            stage,
                            prefetch_metric_value(duration));
  }
  if (!diagnostics_enabled) {
    return;
  }
  COUNTER_ADD(store_prefetch_worker_read_bytes_total, stats.get.read_bytes);
  add_store_prefetch_tier_counter(
      MULTI_COUNTER_store_prefetch_worker_read_tier_objects_total,
      "memory",
      stats.get.memory_objects);
  add_store_prefetch_tier_counter(
      MULTI_COUNTER_store_prefetch_worker_read_tier_objects_total,
      "disk",
      stats.get.disk_objects);
  add_store_prefetch_tier_counter(
      MULTI_COUNTER_store_prefetch_worker_read_tier_bytes_total,
      "memory",
      stats.get.memory_bytes);
  add_store_prefetch_tier_counter(
      MULTI_COUNTER_store_prefetch_worker_read_tier_bytes_total,
      "disk",
      stats.get.disk_bytes);
  add_store_prefetch_tier_counter(
      MULTI_COUNTER_store_prefetch_worker_read_source_objects_total,
      "local",
      stats.get.local_objects);
  add_store_prefetch_tier_counter(
      MULTI_COUNTER_store_prefetch_worker_read_source_objects_total,
      "remote",
      stats.get.remote_objects);
  add_store_prefetch_tier_counter(
      MULTI_COUNTER_store_prefetch_worker_read_source_objects_total,
      "unknown",
      stats.get.location_unknown_objects);
  add_store_prefetch_tier_counter(
      MULTI_COUNTER_store_prefetch_worker_read_source_bytes_total,
      "local",
      stats.get.local_bytes);
  add_store_prefetch_tier_counter(
      MULTI_COUNTER_store_prefetch_worker_read_source_bytes_total,
      "remote",
      stats.get.remote_bytes);
  const std::array<std::pair<const char*, uint64_t>, 2> diag_durations = {{
      {"tier_query", stats.get.mooncake_query_us},
      {"store_queue_wait", stats.get.store_queue_wait_us},
  }};
  for (const auto& [stage, duration] : diag_durations) {
    MULTI_HISTOGRAM_OBSERVE(store_prefetch_worker_latency_microseconds,
                            stage,
                            prefetch_metric_value(duration));
  }
}

// Keep diagnostic reporting off the copy pool.
std::unique_ptr<ThreadPool> create_prefetch_stats_threadpool(
    const Device& device) {
  if (!util::store_prefetch_stats_enabled()) {
    return nullptr;
  }
  return std::make_unique<ThreadPool>(
      /*num_threads=*/1,
      /*init_func=*/[device]() mutable { device.set_device(); },
      /*cpu_binding=*/false,
      /*pool_name=*/"WorkerService.prefetch_stats");
}

}  // namespace

void WorkerService::init_threadpools() {
  auto bind_device = [this]() mutable { device_.set_device(); };
  prefetch_stats_threadpool_ = create_prefetch_stats_threadpool(device_);
  copy_threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/5,
      /*init_func=*/bind_device,
      /*cpu_binding=*/false,
      /*pool_name=*/"WorkerService.copy");
  probe_threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/8,
      /*init_func=*/bind_device,
      /*cpu_binding=*/false,
      /*pool_name=*/"WorkerService.probe");
  threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/4,
      /*init_func=*/bind_device,
      /*cpu_binding=*/false,
      /*pool_name=*/"WorkerService.request");
}

WorkerService::WorkerService(runtime::Options options,
                             const torch::Device& device)
    : options_(options), initialized_(false), device_(device) {
  device_.set_device();
  device_.init_device_context();
  input_stream_ = device_.get_stream_from_pool();
  output_stream_ = device_.get_stream_from_pool();
  init_threadpools();
}

WorkerService::WorkerService(runtime::Options options,
                             const torch::Device& device,
                             std::unique_ptr<Worker> worker)
    : options_(options),
      initialized_(true),
      device_(device),
      worker_(std::move(worker)) {
  device_.set_device();
  device_.init_device_context();
  input_stream_ = device_.get_stream_from_pool();
  output_stream_ = device_.get_stream_from_pool();
  init_threadpools();
}

WorkerService::~WorkerService() {
  if (polling_thread_) {
    stop_polling_.store(true, std::memory_order_relaxed);
    polling_thread_->join();
  }

  threadpool_.reset();
  copy_threadpool_.reset();
  probe_threadpool_.reset();
  prefetch_stats_threadpool_.reset();
}

std::vector<SpeculativeTokenStats>
WorkerService::record_speculative_metrics_from_output(
    const ForwardOutput& output,
    const torch::Tensor& next_tokens) {
  if (output.is_graph_warmup || !output.is_speculative_verify) {
    return {};
  }

  return record_speculative_acceptance(next_tokens,
                                       output.speculative_constrained_mask);
}

void WorkerService::set_worker(std::unique_ptr<Worker> worker) {
  worker_ = std::move(worker);
  initialized_ = true;
}

void WorkerService::step(
    ForwardInput& fwd_input,
    torch::Tensor& next_tokens,
    torch::Tensor& logprobs,
    torch::Tensor& top_tokens,
    torch::Tensor& top_logprobs,
    torch::Tensor& embeddings,
    std::vector<std::vector<torch::Tensor>>& mm_embeddings,
    std::vector<SpeculativeTokenStats>& speculative_token_stats,
    DiTForwardOutput& dit_output,
    torch::Tensor& expert_load_data,
    int64_t& prepared_token,
    torch::Tensor& src_seq_idxes,
    torch::Tensor& out_tokens,
    torch::Tensor& out_logprobs,
    std::vector<JsonObjectOutputError>& json_object_errors,
    std::vector<std::string>& failed_request_ids,
    std::vector<std::string>& unsafe_request_ids,
    std::vector<MMDict>& mm_dict_vec,
    std::vector<std::string>& encoder_traces,
    std::vector<std::optional<EncoderResult>>& encoder_results,
    torch::Tensor& queried_token_ids,
    torch::Tensor& queried_token_logprobs) {
  speculative_token_stats.clear();
  mm_dict_vec.clear();
  const bool use_default_stream =
      !options_.enable_schedule_overlap() && options_.backend() == "llm";
  if (options_.enable_schedule_overlap()) {
    stabilize_schedule_overlap_host_views(fwd_input);
  }
  // execute model
  auto future = worker_->step_async(fwd_input);
  if (!options_.enable_schedule_overlap()) {
    auto forward_outputs = std::move(future).get();
    // convert ForwardOutput to proto::ForwardOutput which contain Tokens.
    if (forward_outputs) {
      DCHECK(forward_outputs.has_value()) << "Failed to execute model";
      auto& sample_output = forward_outputs.value().sample_output;
      const auto& beam_search_output =
          forward_outputs.value().beam_search_output;
      const auto& dit_forward_output =
          forward_outputs.value().dit_forward_output;
      expert_load_data = safe_to(forward_outputs.value().expert_load_data,
                                 torch::kCPU,
                                 /*non_blocking=*/true);
      prepared_token = forward_outputs.value().prepared_token;
      json_object_errors = forward_outputs.value().json_object_errors;
      failed_request_ids = forward_outputs.value().failed_request_ids;
      unsafe_request_ids = forward_outputs.value().unsafe_request_ids;
      mm_dict_vec = std::move(sample_output.mm_dict_vec);
      encoder_traces = std::move(forward_outputs->encoder_traces);
      encoder_results = std::move(forward_outputs.value().encoder_results);
      // Encoder workers return host metadata for both success and failure.
      if (!encoder_results.empty()) {
        return;
      }

      {
        auto copy_output_to_host = [&]() {
          // only driver worker (rank=0) need to fill this
          // [num_seq, ..., embed_dim] FloatTensor
          embeddings = safe_to(sample_output.embeddings,
                               torch::kCPU,
                               /*non_blocking=*/true);

          queried_token_ids = safe_to(sample_output.queried_token_ids,
                                      torch::kCPU,
                                      /*non_blocking=*/true);
          queried_token_logprobs = safe_to(sample_output.queried_token_logprobs,
                                           torch::kCPU,
                                           /*non_blocking=*/true);
          mm_embeddings.clear();
          mm_embeddings.reserve(sample_output.mm_embeddings.size());
          for (const auto& seq_mm_embeddings : sample_output.mm_embeddings) {
            std::vector<torch::Tensor> seq_out;
            seq_out.reserve(seq_mm_embeddings.size());
            for (const auto& mm_embedding : seq_mm_embeddings) {
              seq_out.emplace_back(
                  safe_to(mm_embedding, torch::kCPU, /*non_blocking=*/true));
            }
            mm_embeddings.emplace_back(std::move(seq_out));
          }

          dit_output = dit_forward_output;
          for (auto& tensor : dit_output.tensors) {
            tensor = safe_to(tensor, torch::kCPU, /*non_blocking=*/true);
          }
          for (auto& tensor : dit_output.audio_tensors) {
            tensor = safe_to(tensor, torch::kCPU, /*non_blocking=*/true);
          }

          // [num_seq]
          next_tokens = safe_to(sample_output.next_tokens,
                                torch::kCPU,
                                /*non_blocking=*/true);
          if (next_tokens.defined()) {
            // [num_seq]
            logprobs = safe_to(sample_output.logprobs,
                               torch::kCPU,
                               /*non_blocking=*/true);

            if (!beam_search_output.src_seq_idxes.defined()) {
              // beam search kernel will provide final tokens/logprobs in beam
              // search output, so keep top_tokens/top_logprobs undefined to
              // avoid returning them.
              // [num_seq, topk]
              top_tokens = safe_to(sample_output.top_tokens,
                                   torch::kCPU,
                                   /*non_blocking=*/true);
              // [num_seq, topk]
              top_logprobs = safe_to(sample_output.top_logprobs,
                                     torch::kCPU,
                                     /*non_blocking=*/true);
            }
          }

          // beam search output
          // [num_seq]
          src_seq_idxes = safe_to(beam_search_output.src_seq_idxes,
                                  torch::kCPU,
                                  /*non_blocking=*/true);
          if (src_seq_idxes.defined()) {
            // [num_seq]
            out_tokens = safe_to(beam_search_output.out_tokens,
                                 torch::kCPU,
                                 /*non_blocking=*/true);
            // [num_seq]
            out_logprobs = safe_to(beam_search_output.out_logprobs,
                                   torch::kCPU,
                                   /*non_blocking=*/true);
          }
        };
        if (use_default_stream) {
          copy_output_to_host();
        } else {
          c10::StreamGuard stream_guard = output_stream_->set_stream_guard();
          copy_output_to_host();
        }
        const int sync_status = use_default_stream
                                    ? device_.synchronize_default_stream()
                                    : output_stream_->synchronize();
        CHECK_EQ(sync_status, 0)
            << "Failed to synchronize the forward result stream";
        // Cast to float32 only after D2H DMA completes on host buffers.
        embeddings = safe_to(embeddings, torch::kFloat32);
        out_logprobs = safe_to(out_logprobs, torch::kFloat32);
        speculative_token_stats = record_speculative_metrics_from_output(
            forward_outputs.value(), next_tokens);
      }
    }
  } else {
    auto int_options = torch::TensorOptions().device(torch::kCPU);
    if (worker_->is_driver()) {
      // construct fake output tensor
      int32_t num_decode_seqs =
          get_num_decode_seqs_for_schedule_overlap(fwd_input);
      next_tokens = torch::arange(
          -1, -1 * (num_decode_seqs + 1), -1, int_options.dtype(torch::kInt32));
      std::move(future).deferValue([](auto&&) {});
    }
    expert_load_data = torch::zeros({1, 1}, int_options.dtype(torch::kInt64));
  }
}

void WorkerService::create_polling_shm_thread(
    std::unique_ptr<ForwardSharedMemoryManager> input_shm_manager,
    std::unique_ptr<ForwardSharedMemoryManager> output_shm_manager) {
  polling_thread_ = std::make_unique<std::thread>(
      [this,
       input_shm_manager = std::move(input_shm_manager),
       output_shm_manager = std::move(output_shm_manager)]() mutable {
        device_.set_device();
        Timer timer;
        while (true) {
          ForwardInput fwd_input;
          // NPU graph task updates cannot safely overlap an H2D enqueue from
          // the SHM polling thread. Keep scheduler overlap, but defer device
          // materialization to WorkerImpl's ordered prepare stream.
          const InputDeviceMaterializationPolicy materialization_policy =
              options_.enable_schedule_overlap() && options_.enable_graph()
                  ? InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE
                  : InputDeviceMaterializationPolicy::MATERIALIZE_ON_READ;
          if (!input_shm_manager->input_read(
                  fwd_input, device_, materialization_policy, &stop_polling_)) {
            CHECK(!input_shm_manager->cancelled())
                << "Worker group execution was cancelled; restart the group";
            return;
          }
          timer.reset();
          // model output variables
          torch::Tensor next_tokens;
          torch::Tensor logprobs;
          torch::Tensor top_tokens;
          torch::Tensor top_logprobs;
          torch::Tensor queried_token_ids;
          torch::Tensor queried_token_logprobs;
          torch::Tensor embeddings;
          std::vector<std::vector<torch::Tensor>> mm_embeddings;
          std::vector<SpeculativeTokenStats> speculative_token_stats;
          DiTForwardOutput dit_output;
          torch::Tensor expert_load_data;
          int64_t prepared_token = -1;

          // beam search kernel output
          torch::Tensor src_seq_idxes;
          torch::Tensor out_tokens;
          torch::Tensor out_logprobs;
          std::vector<JsonObjectOutputError> json_object_errors;
          std::vector<std::string> failed_request_ids;
          std::vector<std::string> unsafe_request_ids;
          std::vector<MMDict> mm_dict_vec;
          std::vector<std::string> encoder_traces;
          std::vector<std::optional<EncoderResult>> encoder_results;

          step(fwd_input,
               next_tokens,
               logprobs,
               top_tokens,
               top_logprobs,
               embeddings,
               mm_embeddings,
               speculative_token_stats,
               dit_output,
               expert_load_data,
               prepared_token,
               src_seq_idxes,
               out_tokens,
               out_logprobs,
               json_object_errors,
               failed_request_ids,
               unsafe_request_ids,
               mm_dict_vec,
               encoder_traces,
               encoder_results,
               queried_token_ids,
               queried_token_logprobs);

          const bool shm_write_ok =
              output_shm_manager->raw_output_write(next_tokens,
                                                   logprobs,
                                                   top_tokens,
                                                   top_logprobs,
                                                   embeddings,
                                                   mm_embeddings,
                                                   speculative_token_stats,
                                                   dit_output,
                                                   expert_load_data,
                                                   prepared_token,
                                                   src_seq_idxes,
                                                   out_tokens,
                                                   out_logprobs,
                                                   json_object_errors,
                                                   failed_request_ids,
                                                   unsafe_request_ids,
                                                   mm_dict_vec,
                                                   std::move(encoder_results),
                                                   queried_token_ids,
                                                   queried_token_logprobs,
                                                   encoder_traces);
          CHECK(shm_write_ok) << "Worker output shared memory write failed.";
          COUNTER_ADD(worker_service_latency_seconds, timer.elapsed_seconds());
        }
      });
  return;
}

void WorkerService::Hello(::google::protobuf::RpcController* controller,
                          const proto::Status* request,
                          proto::Status* response,
                          ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  if (!initialized_) {
    ctrl->SetFailed("Server is not initialized");
  } else {
    response->set_ok(true);
  }
  return;
}

void WorkerService::InitModel(::google::protobuf::RpcController* controller,
                              const proto::InitModelRequest* request,
                              proto::Status* response,
                              ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, request, response, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    auto model_weights_path = request->model_weights_path();
    auto random_seed = request->random_seed();
    auto init_future =
        worker_->init_model_async(model_weights_path,
                                  random_seed,
                                  MasterStatus(request->master_status()));
    bool status = std::move(init_future).get();
    if (!status) {
      response->set_ok(false);
      return;
    }

    response->set_ok(true);
  });
  return;
}

void WorkerService::ProcessGroupTest(
    ::google::protobuf::RpcController* controller,
    const proto::Empty* request,
    proto::Status* response,
    ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, request, response, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    auto future = worker_->process_group_test_async();
    std::move(future).get();
    response->set_ok(true);
  });
  return;
}

void WorkerService::ProfileDeviceMemory(
    ::google::protobuf::RpcController* controller,
    const proto::Empty* request,
    proto::DeviceMemory* response,
    ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, request, response, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    auto future = worker_->estimate_kv_cache_capacity_async();
    std::tuple<int64_t, int64_t> result = std::move(future).get();
    response->set_available_memory(std::get<0>(result));
    response->set_total_memory(std::get<1>(result));
  });
  return;
}

void WorkerService::ProfileCacheCapacity(
    ::google::protobuf::RpcController* /*controller*/,
    const proto::Empty* /*request*/,
    proto::CacheBlockCounts* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  cache_block_counts_to_proto(worker_->probe_cache_capacity(), response);
}

void WorkerService::AllocateKVCache(
    ::google::protobuf::RpcController* /*controller*/,
    const proto::AllocateKVCacheRequest* request,
    proto::AllocateKVCacheResponse* response,
    ::google::protobuf::Closure* done) {
  // KV transfer initialization needs the native worker thread stack.
  threadpool_->schedule([this, request, response, done]() {
    brpc::ClosureGuard done_guard(done);
    CacheBlockCounts hbm;
    if (!cache_block_counts_from_proto(request->hbm(), &hbm) || hbm.empty()) {
      response->set_ok(false);
      return;
    }
    const CacheAllocation allocation = worker_->allocate_kv_cache(hbm);
    response->set_ok(allocation.ok);
    if (allocation.ok) {
      cache_block_counts_to_proto(allocation.hbm, response->mutable_hbm());
      cache_block_counts_to_proto(allocation.host, response->mutable_host());
      store_probe_keys_to_worker_response(allocation.store_key_prefixes,
                                          response);
      response->set_store_ready(allocation.store_ready);
    }
  });
}

void WorkerService::SetSpeculativeValidateTimePredictor(
    ::google::protobuf::RpcController* /*controller*/,
    const proto::SpeculativeValidateTimePredictor* /*request*/,
    proto::Status* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  LOG_FIRST_N(WARNING, 1)
      << "SetSpeculativeValidateTimePredictor is no longer supported";
  response->set_ok(/*value=*/false);
}

void WorkerService::GetCacheInfo(::google::protobuf::RpcController* controller,
                                 const proto::Empty* req,
                                 proto::CacheInfo* resp,
                                 ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    uint64_t cluster_id;
    std::string addr;
    uint16_t listen_port;
    worker_->get_cache_info(cluster_id, addr, listen_port);
    resp->set_cluster_id(cluster_id);
    resp->set_addr(addr);
    resp->set_listen_port(listen_port);
  });
  return;
}

void WorkerService::PullKVCache(::google::protobuf::RpcController* controller,
                                const proto::PullKVCacheRequest* req,
                                proto::Status* resp,
                                ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    std::vector<KVTransferMapping> mappings;
    mappings.reserve(req->mappings_size());
    for (const proto::KVTransferMapping& proto_mapping : req->mappings()) {
      KVTransferMapping mapping;
      mapping.group_id = proto_mapping.group_id();
      mapping.local_ids.assign(proto_mapping.local_ids().begin(),
                               proto_mapping.local_ids().end());
      mapping.remote_ids.assign(proto_mapping.remote_ids().begin(),
                                proto_mapping.remote_ids().end());
      mappings.emplace_back(std::move(mapping));
    }
    auto future = worker_->pull_kv_blocks_async(
        req->cluster_id(), req->addr(), mappings, req->rpc_attempt_id());
    bool status = std::move(future).get();
    resp->set_ok(status);
  });
  return;
}

void WorkerService::TransferBlocks(
    ::google::protobuf::RpcController* controller,
    const proto::BlockTransferInfos* req,
    proto::TransferStatus* resp,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  std::vector<BlockTransferInfo> block_transfer_info;
  uint64_t batch_id = proto_to_block_transfer_info(*req, block_transfer_info);

  resp->set_success_cnt(
      worker_->transfer_kv_blocks(batch_id, std::move(block_transfer_info)));
  return;
}

void WorkerService::PrefetchFromStorage(google::protobuf::RpcController*,
                                        const proto::PrefetchRequest* req,
                                        proto::PrefetchResponse* resp,
                                        google::protobuf::Closure* done) {
  const auto submitted = std::chrono::steady_clock::now();
  copy_threadpool_->schedule([this, req, resp, done, submitted]() {
    brpc::ClosureGuard done_guard(done);
    StoragePrefetchRequest request;
    if (!worker_ || !proto_to_storage_prefetch_request(*req, &request)) {
      LOG(ERROR) << "Invalid Store prefetch request";
      return;
    }
    PrefetchWorkerStats stats;
    stats.requested_blocks = request.blocks.size();
    Slice<BlockTransferInfo> blocks(request.blocks.data(),
                                    request.blocks.size());
    const auto started = std::chrono::steady_clock::now();
    const auto hits = worker_->prefetch_kv_blocks(blocks, &stats.get);
    const auto ended = std::chrono::steady_clock::now();
    stats.prefetch_queue_wait_us =
        std::chrono::duration_cast<std::chrono::microseconds>(started -
                                                              submitted)
            .count();
    stats.total_us =
        std::chrono::duration_cast<std::chrono::microseconds>(ended - submitted)
            .count();
    const uint64_t elapsed = stats.total_us - stats.prefetch_queue_wait_us;
    const uint64_t exec_us =
        elapsed - std::min<uint64_t>(elapsed, stats.get.store_queue_wait_us);
    stats.mooncake_get_us =
        exec_us - std::min<uint64_t>(exec_us, stats.get.mooncake_query_us);
    const bool valid = hits.size() == stats.requested_blocks;
    const size_t prefix =
        valid ? std::find(hits.begin(), hits.end(), 0) - hits.begin() : 0;
    stats.hit_blocks = std::count(hits.begin(), hits.end(), 1);
    resp->set_prefix(prefix);
    resp->set_ok(valid);
    prefetch_worker_stats_to_proto(stats, resp->mutable_stats());
    if (prefetch_stats_threadpool_) {
      prefetch_stats_threadpool_->schedule([stats, valid] {
        record_store_prefetch_worker_metrics(stats, valid, true);
      });
    } else {
      record_store_prefetch_worker_metrics(stats, valid, false);
    }
  });
}

void WorkerService::ProbeStorage(
    google::protobuf::RpcController* /*controller*/,
    const proto::ProbeStorageRequest* req,
    proto::ProbeStorageResponse* resp,
    google::protobuf::Closure* done) {
  probe_threadpool_->schedule([this, req, resp, done]() {
    brpc::ClosureGuard done_guard(done);
    if (worker_ == nullptr || req == nullptr || resp == nullptr) {
      if (resp != nullptr) {
        resp->set_ok(false);
      }
      return;
    }
    StorageProbeRequest probe;
    if (!proto_to_storage_probe_request(*req, &probe)) {
      resp->set_ok(false);
      return;
    }
    std::optional<StorageProbeResult> result = worker_->probe_storage(probe);
    if (!result.has_value()) {
      resp->set_ok(false);
      return;
    }
    storage_probe_result_to_proto(*result, resp);
  });
}

void WorkerService::LinkCluster(::google::protobuf::RpcController* controller,
                                const proto::ClusterInfo* req,
                                proto::Status* resp,
                                ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    std::vector<uint64_t> cluster_ids(req->cluster_ids().begin(),
                                      req->cluster_ids().end());
    std::vector<std::string> addrs(req->addrs().begin(), req->addrs().end());
    std::vector<uint16_t> ports(req->ports().begin(), req->ports().end());

    std::string error;
    const bool ok = worker_->link_cluster(cluster_ids, addrs, ports, &error);
    resp->set_ok(ok);
    if (!ok) {
      resp->set_status_msg(error.empty() ? "Worker rejected LinkCluster"
                                         : error);
    }
  });
  return;
}

void WorkerService::UnlinkCluster(::google::protobuf::RpcController* controller,
                                  const proto::ClusterInfo* req,
                                  proto::Status* resp,
                                  ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    std::vector<uint64_t> cluster_ids(req->cluster_ids().begin(),
                                      req->cluster_ids().end());
    std::vector<std::string> addrs(req->addrs().begin(), req->addrs().end());
    std::vector<uint16_t> ports(req->ports().begin(), req->ports().end());

    bool status = worker_->unlink_cluster(cluster_ids, addrs, ports);
    resp->set_ok(status);
  });
  return;
}

void WorkerService::UpdateWeights(::google::protobuf::RpcController* controller,
                                  const proto::UpdateWeightsRequest* req,
                                  proto::Status* resp,
                                  ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    bool status = worker_->update_weights(req->weights_path());
    resp->set_ok(status);
  });
}

void WorkerService::LoadLoraAdapter(
    ::google::protobuf::RpcController* controller,
    const proto::LoadLoraAdapterRequest* req,
    proto::Status* resp,
    ::google::protobuf::Closure* done) {
  // Runs on the worker's threadpool: same executor as ExecuteModel and
  // model init, so the device memcpy stream is already primed for this
  // thread and .to(device) succeeds. Running the load inline in the
  // API handler thread reproducibly crashes with aclrtMemcpy 107017 on
  // CANN 8.5 -- this is the whole reason the load is an RPC.
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    bool status =
        worker_->load_lora_adapter(req->lora_name(),
                                   req->lora_path(),
                                   req->base_model_name(),
                                   static_cast<uint64_t>(req->lora_int_id()));
    resp->set_ok(status);
  });
}

void WorkerService::UnloadLoraAdapter(
    ::google::protobuf::RpcController* controller,
    const proto::UnloadLoraAdapterRequest* req,
    proto::Status* resp,
    ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    bool status = worker_->unload_lora_adapter(req->lora_name());
    resp->set_ok(status);
  });
}

void WorkerService::Sleep(::google::protobuf::RpcController* controller,
                          const proto::SleepRequest* req,
                          proto::Status* resp,
                          ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    bool status = worker_->sleep(MasterStatus(req->master_status()));
    resp->set_ok(status);
  });

  return;
}

void WorkerService::Wakeup(::google::protobuf::RpcController* controller,
                           const proto::WakeupRequest* req,
                           proto::Status* resp,
                           ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    WakeupOptions options;
    options.master_status = MasterStatus(req->master_status());
    // Unmarshal weight segments
    bool status = worker_->wakeup(options);
    resp->set_ok(status);
  });

  return;
}

void WorkerService::StartProfile(::google::protobuf::RpcController* controller,
                                 const proto::Empty* req,
                                 proto::Status* resp,
                                 ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    bool status = worker_->start_profile();
    resp->set_ok(status);
  });

  return;
}

void WorkerService::StopProfile(::google::protobuf::RpcController* controller,
                                const proto::Empty* req,
                                proto::Status* resp,
                                ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    bool status = worker_->stop_profile();
    resp->set_ok(status);
  });

  return;
}

void WorkerService::ExecuteModel(::google::protobuf::RpcController* controller,
                                 const proto::ForwardInput* pb_forward_input,
                                 proto::ForwardOutput* pb_forward_output,
                                 ::google::protobuf::Closure* done) {
  threadpool_->schedule(
      [this, controller, pb_forward_input, pb_forward_output, done]() {
        brpc::ClosureGuard done_guard(done);
        // convert proto::ForwardInput to ForwardInput

        Timer timer;
        ForwardInput forward_input;
        CHECK(pb_forward_input->has_packed_input())
            << "ForwardInput must be sent via packed_input";
        packed_proto_to_forward_input(pb_forward_input->packed_input(),
                                      forward_input,
                                      device_,
                                      input_stream_.get());

        // model output
        torch::Tensor next_tokens;
        torch::Tensor logprobs;
        torch::Tensor top_tokens;
        torch::Tensor top_logprobs;
        torch::Tensor queried_token_ids;
        torch::Tensor queried_token_logprobs;
        torch::Tensor embeddings;
        std::vector<std::vector<torch::Tensor>> mm_embeddings;
        std::vector<SpeculativeTokenStats> speculative_token_stats;
        DiTForwardOutput dit_output;
        torch::Tensor expert_load_data;
        int64_t prepared_token = -1;
        // beam search kernel output
        torch::Tensor src_seq_idxes;
        torch::Tensor out_tokens;
        torch::Tensor out_logprobs;
        std::vector<JsonObjectOutputError> json_object_errors;
        std::vector<std::string> failed_request_ids;
        std::vector<std::string> unsafe_request_ids;
        std::vector<MMDict> mm_dict_vec;
        std::vector<std::string> encoder_traces;
        std::vector<std::optional<EncoderResult>> encoder_results;

        try {
          step(forward_input,
               next_tokens,
               logprobs,
               top_tokens,
               top_logprobs,
               embeddings,
               mm_embeddings,
               speculative_token_stats,
               dit_output,
               expert_load_data,
               prepared_token,
               src_seq_idxes,
               out_tokens,
               out_logprobs,
               json_object_errors,
               failed_request_ids,
               unsafe_request_ids,
               mm_dict_vec,
               encoder_traces,
               encoder_results,
               queried_token_ids,
               queried_token_logprobs);
        } catch (const std::exception& error) {
          static_cast<brpc::Controller*>(controller)
              ->SetFailed(brpc::EINTERNAL,
                          /*reason_fmt=*/"Worker forward failed: %s",
                          error.what());
          return;
        }
        // convert to proto output
        forward_output_to_proto(next_tokens,
                                logprobs,
                                top_tokens,
                                top_logprobs,
                                embeddings,
                                mm_embeddings,
                                speculative_token_stats,
                                expert_load_data,
                                prepared_token,
                                src_seq_idxes,
                                out_tokens,
                                out_logprobs,
                                dit_output,
                                json_object_errors,
                                failed_request_ids,
                                unsafe_request_ids,
                                pb_forward_output,
                                mm_dict_vec,
                                encoder_results,
                                queried_token_ids,
                                queried_token_logprobs);
        append_encoder_traces(encoder_traces, pb_forward_output);
        COUNTER_ADD(worker_service_latency_seconds, timer.elapsed_seconds());
      });
}

void WorkerService::GetLastStepResult(
    ::google::protobuf::RpcController* controller,
    const proto::Empty* req,
    proto::ForwardOutput* pb_forward_output,
    ::google::protobuf::Closure* done) {
  threadpool_->schedule([this,
                         controller,
                         req,
                         pb_forward_output,
                         done]() mutable {
    brpc::ClosureGuard done_guard(done);
    const bool use_default_stream =
        !options_.enable_schedule_overlap() && options_.backend() == "llm";
    auto future = worker_->get_last_step_result_async();
    auto forward_outputs = std::move(future).get();
    if (forward_outputs) {
      ForwardOutput& forward_output = forward_outputs.value();
      const auto& sample_output = forward_output.sample_output;
      int64_t prepared_token = forward_output.prepared_token;
      const auto& beam_search_output = forward_output.beam_search_output;
      const bool is_driver = worker_->is_driver();
      const bool enable_eplb = ::xllm::EPLBConfig::get_instance().enable_eplb();
      torch::Tensor expert_load_data;
      torch::Tensor embeddings;
      torch::Tensor next_tokens;
      torch::Tensor logprobs;
      torch::Tensor top_tokens;
      torch::Tensor top_logprobs;
      torch::Tensor queried_token_ids;
      torch::Tensor queried_token_logprobs;
      torch::Tensor src_seq_idxes;
      torch::Tensor out_tokens;
      torch::Tensor out_logprobs;
      std::vector<SpeculativeTokenStats> speculative_token_stats;

      auto retire_async_side_channels = [&]() {
        auto append_unique_ids = [](std::vector<std::string>& dst,
                                    const std::vector<std::string>& src) {
          if (src.empty()) {
            return;
          }
          std::unordered_set<std::string> seen(dst.begin(), dst.end());
          dst.reserve(dst.size() + src.size());
          for (const std::string& id : src) {
            if (seen.insert(id).second) {
              dst.push_back(id);
            }
          }
        };
        // Retire pending RDMA PUSH transfers first so timeout cancellation
        // aborts layer_synchronizer before waiting on layerwise Prefill KV.
        for (const PendingKVTransfer& pending_transfer :
             forward_output.pending_kv_transfers) {
          if (pending_transfer.completion == nullptr) {
            continue;
          }
          KvPushFailureIds failures = finalize_local_kv_push_failures(
              *pending_transfer.completion,
              pending_transfer.canonical_request_ids,
              pending_transfer.kv_cache_transfer_mode,
              pending_transfer.instance_role);
          append_unique_ids(forward_output.failed_request_ids,
                            failures.failed_request_ids);
          append_unique_ids(forward_output.unsafe_request_ids,
                            failures.unsafe_request_ids);
        }
        for (const auto& prefill_context :
             forward_output.pending_prefill_kv_contexts) {
          if (prefill_context != nullptr) {
            CHECK(prefill_context->complete_and_retire())
                << "Prefill layerwise KV execution/save/PUSH failed; "
                   "shared cache buffers cannot be reused";
          }
        }
        if (forward_output.pending_host_kv_load != nullptr &&
            forward_output.pending_host_kv_load->active()) {
          c10::StreamGuard stream_guard = output_stream_->set_stream_guard();
          forward_output.pending_host_kv_load->drain(device_);
        }
      };

      if (!is_driver) {
        if (enable_eplb && forward_output.expert_load_data.defined()) {
          auto copy_eplb_to_host = [&]() {
            expert_load_data = safe_to(forward_output.expert_load_data,
                                       torch::kCPU,
                                       /*non_blocking=*/true);
          };
          if (use_default_stream) {
            copy_eplb_to_host();
          } else {
            c10::StreamGuard stream_guard = output_stream_->set_stream_guard();
            if (forward_output.ready_event != nullptr) {
              CHECK(output_stream_->wait_event(forward_output.ready_event))
                  << "wait forward output ready event failed.";
            }
            copy_eplb_to_host();
          }
          const int sync_status = use_default_stream
                                      ? device_.synchronize_default_stream()
                                      : output_stream_->synchronize();
          CHECK_EQ(sync_status, 0)
              << "Failed to synchronize the last step result stream";
        } else if (forward_output.ready_event != nullptr) {
          CHECK(forward_output.ready_event->synchronize())
              << "wait forward output ready event failed.";
        }
        retire_async_side_channels();
#if defined(USE_NPU)
        if (!use_default_stream) {
          DeviceMonitor::get_instance().update_active_activation_memory(
              device_.index());
        }
#endif
        if (enable_eplb || !forward_output.json_object_errors.empty() ||
            !forward_output.failed_request_ids.empty() ||
            !forward_output.unsafe_request_ids.empty()) {
          const std::vector<std::vector<torch::Tensor>> mm_embeddings;
          const std::vector<MMDict> empty_mm_dict_vec;
          forward_output_to_proto(next_tokens,
                                  logprobs,
                                  top_tokens,
                                  top_logprobs,
                                  embeddings,
                                  mm_embeddings,
                                  speculative_token_stats,
                                  expert_load_data,
                                  prepared_token,
                                  src_seq_idxes,
                                  out_tokens,
                                  out_logprobs,
                                  /*dit_output=*/{},
                                  forward_output.json_object_errors,
                                  forward_output.failed_request_ids,
                                  forward_output.unsafe_request_ids,
                                  pb_forward_output,
                                  empty_mm_dict_vec);
        }
      } else {
        auto copy_output_to_host = [&]() {
          expert_load_data = safe_to(forward_output.expert_load_data,
                                     torch::kCPU,
                                     /*non_blocking=*/true);

          // [num_seq, ..., embed_dim]
          embeddings = safe_to(sample_output.embeddings,
                               torch::kCPU,
                               /*non_blocking=*/true);

          queried_token_ids = safe_to(sample_output.queried_token_ids,
                                      torch::kCPU,
                                      /*non_blocking=*/true);
          queried_token_logprobs = safe_to(sample_output.queried_token_logprobs,
                                           torch::kCPU,
                                           /*non_blocking=*/true);

          // [num_seq]
          next_tokens = forward_output.next_tokens_host.defined()
                            ? forward_output.next_tokens_host
                            : safe_to(sample_output.next_tokens,
                                      /*device=*/torch::kCPU,
                                      /*non_blocking=*/true);
          if (next_tokens.defined() || enable_eplb) {
            // [num_seq] FloatTensor
            logprobs = safe_to(sample_output.logprobs,
                               torch::kCPU,
                               /*non_blocking=*/true);
            // [num_seq, topk]
            top_tokens = safe_to(sample_output.top_tokens,
                                 torch::kCPU,
                                 /*non_blocking=*/true);
            // [num_seq, topk]
            top_logprobs = safe_to(sample_output.top_logprobs,
                                   torch::kCPU,
                                   /*non_blocking=*/true);
            // [num_seq]
            src_seq_idxes = safe_to(beam_search_output.src_seq_idxes,
                                    torch::kCPU,
                                    /*non_blocking=*/true);
            // [num_seq]
            out_tokens = safe_to(beam_search_output.out_tokens,
                                 torch::kCPU,
                                 /*non_blocking=*/true);
            // [num_seq]
            out_logprobs = safe_to(beam_search_output.out_logprobs,
                                   torch::kCPU,
                                   /*non_blocking=*/true);
          }
        };

        if (use_default_stream) {
          copy_output_to_host();
        } else {
          c10::StreamGuard stream_guard = output_stream_->set_stream_guard();
          if (forward_output.ready_event != nullptr) {
            CHECK(output_stream_->wait_event(forward_output.ready_event))
                << "wait forward output ready event failed.";
          }
          copy_output_to_host();
        }
        const int sync_status = use_default_stream
                                    ? device_.synchronize_default_stream()
                                    : output_stream_->synchronize();
        CHECK_EQ(sync_status, 0)
            << "Failed to synchronize the last step result stream";
        // Cast to float32 only after D2H DMA completes on host buffers.
        embeddings = safe_to(embeddings, torch::kFloat32);
        out_logprobs = safe_to(out_logprobs, torch::kFloat32);
        retire_async_side_channels();
#if defined(USE_NPU)
        if (!use_default_stream) {
          DeviceMonitor::get_instance().update_active_activation_memory(
              device_.index());
        }
#endif
        speculative_token_stats =
            record_speculative_metrics_from_output(forward_output, next_tokens);

        const auto& dit_output = forward_output.dit_forward_output;
        if (next_tokens.defined() || !dit_output.tensors.empty() ||
            !dit_output.text_output.empty() ||
            !dit_output.audio_tensors.empty() ||
            (dit_output.error_status.has_value() &&
             !dit_output.error_status->ok()) ||
            enable_eplb || !forward_output.json_object_errors.empty() ||
            !forward_output.failed_request_ids.empty() ||
            !forward_output.unsafe_request_ids.empty() ||
            !sample_output.mm_dict_vec.empty() ||
            !forward_output.encoder_traces.empty()) {
          const std::vector<std::vector<torch::Tensor>> mm_embeddings;
          forward_output_to_proto(next_tokens,
                                  logprobs,
                                  top_tokens,
                                  top_logprobs,
                                  embeddings,
                                  mm_embeddings,
                                  speculative_token_stats,
                                  expert_load_data,
                                  prepared_token,
                                  src_seq_idxes,
                                  out_tokens,
                                  out_logprobs,
                                  dit_output,
                                  forward_output.json_object_errors,
                                  forward_output.failed_request_ids,
                                  forward_output.unsafe_request_ids,
                                  pb_forward_output,
                                  sample_output.mm_dict_vec,
                                  forward_output.encoder_results,
                                  queried_token_ids,
                                  queried_token_logprobs);
          append_encoder_traces(forward_output.encoder_traces,
                                pb_forward_output);
        }
      }
    }
  });
  return;
}

void WorkerService::GetActiveActivationMemory(
    ::google::protobuf::RpcController* controller,
    const proto::Empty* req,
    proto::ActivationMemory* resp,
    ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    auto future = worker_->get_active_activation_memory_async();
    int64_t active_activation_memory = std::move(future).get();
    resp->set_active_activation_memory(active_activation_memory);
  });
  return;
}

void WorkerService::PrepareEmbeddingReceive(
    google::protobuf::RpcController* /*controller*/,
    const proto::PrepareEmbeddingReceiveRequest* request,
    proto::PrepareEmbeddingReceiveResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  auto items = proto_to_embedding_receive_items(*request);
  if (!items) {
    embedding_receive_preparation_to_proto(
        {{StatusCode::INVALID_ARGUMENT, "invalid receive manifest"},
         {},
         /*may_hold_allocation=*/false},
        response);
    return;
  }
  embedding_receive_preparation_to_proto(
      worker_->prepare_embedding_receive(request->attach_id(),
                                         request->quarantine_ttl_ms(),
                                         std::move(*items)),
      response);
}

void WorkerService::FreeEmbeddingReceive(
    google::protobuf::RpcController* /*controller*/,
    const proto::FreeEmbeddingReceiveRequest* request,
    proto::Status* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  worker_->free_embedding_receive(request->attach_id(), request->immediate());
  response->set_ok(true);
}

void WorkerService::AcceptEmbeddingDelivery(
    google::protobuf::RpcController* controller,
    const proto::AcceptEmbeddingDeliveryRequest* request,
    proto::AcceptEmbeddingDeliveryResponse* response,
    google::protobuf::Closure* done) {
  if (handle_batched_accept_embedding_delivery(
          controller,
          *request,
          response,
          done,
          [this](std::vector<EmbeddingDeliveryPlan> plans,
                 EmbeddingDeliveryBatchCallback complete) {
            worker_->accept_embedding_deliveries_async(std::move(plans))
                .via(&folly::InlineExecutor::instance())
                .thenValue(std::move(complete));
          })) {
    return;
  }
  if (controller != nullptr && controller->IsCanceled()) {
    brpc::ClosureGuard guard(done);
    embedding_delivery_acceptance_to_proto(
        {EmbeddingAcceptCode::REJECTED, "accept RPC was cancelled"}, response);
    return;
  }
  auto plan = proto_to_embedding_delivery_plan(request->plan());
  if (!plan) {
    brpc::ClosureGuard guard(done);
    embedding_delivery_acceptance_to_proto(
        {EmbeddingAcceptCode::REJECTED, "invalid embedding delivery plan"},
        response);
    return;
  }
  worker_->accept_embedding_delivery_async(std::move(*plan))
      .via(&folly::InlineExecutor::instance())
      .thenValue([response, done](EmbeddingDeliveryAcceptance result) {
        brpc::ClosureGuard guard(done);
        embedding_delivery_acceptance_to_proto(result, response);
      });
}

void WorkerService::CancelEmbeddingRequest(
    google::protobuf::RpcController* /*controller*/,
    const proto::AbortEmbeddingReceiveRequest* request,
    proto::Status* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  response->set_ok(worker_->cancel_embedding_request(request->request_uid()));
}
void WorkerService::InitEmbeddingResources(
    google::protobuf::RpcController* /*controller*/,
    const proto::Empty* /*request*/,
    proto::Status* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  response->set_ok(worker_->init_embedding_resources());
}

void WorkerService::ShutdownEmbeddingResources(
    google::protobuf::RpcController* /*controller*/,
    const proto::Empty* /*request*/,
    proto::Status* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  response->set_ok(worker_->shutdown_embedding_resources());
}

}  // namespace xllm
