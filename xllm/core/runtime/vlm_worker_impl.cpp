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

#include "vlm_worker_impl.h"

#include <c10/core/DeviceGuard.h>
#include <folly/Unit.h>
#include <folly/futures/Future.h>
#include <glog/logging.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>

#include "common/constants.h"
#include "common/device_monitor.h"
#include "common/macros.h"
#include "common/metrics.h"
#include "core/framework/config/load_config.h"
#if defined(USE_NPU)
#include "core/framework/embedding_transfer/mooncake_embedding_transfer.h"
#endif
#include "core/framework/kv_cache_transfer/hierarchy_kv_cache_transfer.h"
#include "core/framework/kv_cache_transfer/kv_transfer_completion.h"
#include "core/framework/model/model_args.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/framework/sampling/sampler.h"
#include "core/platform/platform.h"
#include "core/runtime/py_multimodal_executor.h"
#include "framework/kv_cache/kv_cache.h"
#include "framework/model/model_input_params.h"
#include "framework/state_dict/state_dict.h"
#include "models/llm/py_causal_lm.h"
#include "models/model_registry.h"
#include "runtime/params_utils.h"
#include "util/scope_guard.h"
#include "util/threadpool.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

namespace {

StreamEventPtr record_current_stream_event(const Device& device) {
  std::unique_ptr<Stream> stream = device.current_stream();
  return stream->record_event_or_sync();
}

// Tells the caching allocator that `stream` reads the tensor, so the block is
// not reused before that stream finishes.
void record_stream_on(const torch::Tensor& tensor, const Stream* stream) {
  if (stream == nullptr || !tensor.defined()) {
    return;
  }
  tensor.record_stream(stream->get_stream()->unwrap());
}

torch::Tensor select_hidden_rows(const torch::Tensor& hidden_states,
                                 const torch::Tensor& selected_idxes) {
  if (!hidden_states.defined() || !selected_idxes.defined() ||
      selected_idxes.numel() == 0) {
    return torch::Tensor();
  }
  torch::Tensor idxes = selected_idxes.to(
      torch::dtype(torch::kLong).device(hidden_states.device()),
      /*non_blocking=*/false);
  return hidden_states.index_select(/*dim=*/0, idxes).contiguous();
}

// Only received items carry an mm_item_index; locally processed media does not.
bool holds_received_embeddings(const MMBatchData& mm_data) {
  for (const auto& entry : mm_data.mm_data_vec()) {
    if (entry.empty() || !entry.hold<MMItemVec>()) {
      continue;
    }
    for (const auto& item : entry.items<MMItemVec>()) {
      if (item.state().mm_item_index().has_value() && item.is_embedded()) {
        return true;
      }
    }
  }
  return false;
}

std::unique_ptr<EmbeddingReceivePool> make_embedding_receive_pool(
    uint32_t rank,
    const torch::Device& device,
    const runtime::Options& options) {
  EmbeddingReceivePool::Options pool_options;
  pool_options.slab.capacity_bytes =
      options.embedding_receive_pool_size() * kBytesPerMiB;
  pool_options.rank = rank;
  pool_options.slab.device = device;
#if defined(USE_NPU)
  pool_options.open_memory = [port = options.transfer_listen_port()](
                                 RegisteredSlabPool::Options& slab,
                                 std::string& endpoint) {
    auto transfer = MooncakeEmbeddingTransfer::open(port, slab.device);
    if (!transfer) {
      return false;
    }
    endpoint = transfer->endpoint();
    slab = MooncakeEmbeddingTransfer::build_slab_options(
        transfer, slab.capacity_bytes, slab.device);
    return true;
  };
  pool_options.record_release_event = [receive_device = device] {
    Device device(receive_device);
    device.set_device();
    // The event fences only the deleter's stream. Order it after all consumers
    // or wait on the host before dropping the final alias. NO_SYNC collectors
    // retain inputs through ready_event.
    StreamEventPtr event = device.current_stream()->record_event();
    CHECK(event) << "Embedding receive release event unavailable";
    return [event = std::move(event), device]() {
      device.set_device();
      return event->query();
    };
  };
#endif
  return std::make_unique<EmbeddingReceivePool>(std::move(pool_options));
}

}  // namespace

VLMWorkerImpl::VLMWorkerImpl(const ParallelArgs& parallel_args,
                             const torch::Device& device,
                             const runtime::Options& options)
    : WorkerImpl(parallel_args, device, options) {
  if (options.embedding_receive_pool_size() > 0) {
    embedding_receive_pool_ = make_embedding_receive_pool(
        static_cast<uint32_t>(parallel_args.rank()), device, options);
  }
  device_.set_device();
}

VLMWorkerImpl::~VLMWorkerImpl() { shutdown_embedding_resources(); }

EmbeddingReceivePool* VLMWorkerImpl::ready_pool() {
  return embedding_receive_ready_ ? embedding_receive_pool_.get() : nullptr;
}

EmbeddingReceivePreparation VLMWorkerImpl::prepare_embedding_receive(
    const std::string& attach_id,
    uint32_t quarantine_ttl_ms,
    std::vector<EmbeddingReceiveItem> items) {
  auto* pool = ready_pool();
  if (pool == nullptr) {
    return WorkerImpl::prepare_embedding_receive(
        attach_id, quarantine_ttl_ms, std::move(items));
  }
  return pool->prepare(attach_id, quarantine_ttl_ms, std::move(items));
}

void VLMWorkerImpl::free_embedding_receive(const std::string& attach_id,
                                           bool immediate) {
  if (!attach_id.empty()) {
    received_embeddings_.erase_request(attach_id);
  }
  auto* pool = ready_pool();
  if (pool == nullptr) {
    return;
  }
  pool->free(attach_id, immediate);
}

bool VLMWorkerImpl::init_embedding_resources() {
  if (embedding_receive_pool_ == nullptr) {
    return false;
  }
  const auto dim = embedding_dim(context_.get_model_args());
  ProcessGroup* group = context_.get_parallel_args().embedding_shard_group_;
  if (!dim || group == nullptr ||
      !embedding_receive_pool_->init(
          *dim, dtype_, static_cast<uint32_t>(group->world_size()))) {
    return false;
  }
  embedding_receive_ready_ = true;
  return true;
}

bool VLMWorkerImpl::shutdown_embedding_resources() {
  if (embedding_receive_pool_ == nullptr) {
    return false;
  }
  // Drain in-flight releases before clearing readiness.
  embedding_receive_pool_->shutdown(kEmbeddingShutdownTimeout);
  embedding_receive_ready_ = false;
  return true;
}

void VLMWorkerImpl::attach_received_embeddings(ForwardInput& input) {
  auto* pool = ready_pool();
  if (pool == nullptr) {
    return;
  }
  auto& mm_data = input.input_params.multimodal.mm_data;
  const auto& scheduled = mm_data.mm_data_vec();
  const auto& sequence_attach_ids =
      input.input_params.embedding.sequence_attach_ids;
  std::vector<EmbeddingReceivePool::Acquisition> requested;
  for (size_t entry_index = 0; entry_index < scheduled.size(); ++entry_index) {
    const auto& entry = scheduled[entry_index];
    if (entry.empty() || !entry.hold<MMItemVec>()) {
      continue;
    }
    const auto& items = entry.items<MMItemVec>();
    for (size_t item_index = 0; item_index < items.size(); ++item_index) {
      const auto& state = items[item_index].state();
      const auto item_identity = state.mm_item_index();
      // Locally processed media has no multimodal item index.
      if (!item_identity.has_value()) {
        continue;
      }
      const int32_t seq_index = state.seq_index();
      CHECK(seq_index >= 0 &&
            static_cast<size_t>(seq_index) < sequence_attach_ids.size())
          << "Received embedding has no owning sequence: seq_index="
          << seq_index;
      const std::string& attach_id = sequence_attach_ids[seq_index];
      CHECK(!attach_id.empty())
          << "Received embedding has no attach id: seq_index=" << seq_index;
      requested.emplace_back(
          EmbeddingReceivePool::Acquisition{attach_id, *item_identity});
    }
  }
  // Every TP rank must issue the same gathers in the same order. Items already
  // rebuilt by an earlier chunk are reused, and repeated (attach_id,
  // mm_item_index) keys in the same batch (e.g. n > 1) are deduplicated in
  // first-seen order.
  const std::vector<EmbeddingReceivePool::Acquisition> missing =
      received_embeddings_.collect_missing(requested);
  if (!missing.empty()) {
    auto raw_shards = pool->acquire_received_shards(missing);
    CHECK_EQ(raw_shards.size(), missing.size());
    {
      std::vector<EmbeddingReceivePool::Shard> acquired;
      acquired.reserve(raw_shards.size());
      // `missing` comes from the scheduled batch, so every rank asks for the
      // same items in the same order. A rank that finds no shard here would
      // send a differently shaped contribution and hang the gather, so fail
      // while the cause is still visible.
      for (size_t index = 0; index < raw_shards.size(); ++index) {
        CHECK(raw_shards[index].has_value())
            << "Received embedding has no local shard: attach_id="
            << missing[index].attach_id
            << ", mm_item_index=" << missing[index].mm_item_index;
        acquired.emplace_back(*raw_shards[index]);
      }
      std::vector<torch::Tensor> rebuilt =
          rebuild_received_embeddings(acquired);
      CHECK_EQ(rebuilt.size(), acquired.size());
      for (torch::Tensor& tensor : rebuilt) {
        // Rebuilt tensors are allocated on the current prepare stream and later
        // consumed on compute_stream_.
        record_stream_on(tensor, compute_stream_.get());
      }
      received_embeddings_.insert_batch(acquired, std::move(rebuilt));
    }
    // Stream-ordering contract: prepare_work_before_execute_on_stream installs
    // a StreamGuard for prepare_stream, rebuild_received_embeddings calls
    // allgather_base_sync (whose Work::wait() orders HCCL completion onto the
    // current stream), and release_received_shards records its release event on
    // this same current stream. For a single-item gather whose input is the
    // slab tensor directly, safe slab reuse depends on this exact ordering.
    pool->release_received_shards(raw_shards);
  }

  // A request's earlier items are consumed or fully prefix-cached once a later
  // item of the same request is scheduled, so their rebuild and their shard
  // return now.
  std::unordered_map<std::string, uint32_t> earliest_item;
  if (!requested.empty()) {
    // A rebuilt embedding must survive until its item's last chunk, so an item
    // that finished its last chunk drops its entry now.
    std::vector<std::pair<std::string, uint32_t>> completed;
    const std::vector<std::optional<torch::Tensor>> cached_rebuilt =
        received_embeddings_.find_batch(requested);
    size_t requested_index = 0;
    auto entries = std::move(mm_data).take_entries();
    for (auto& entry : entries) {
      if (entry.empty() || !entry.hold<MMItemVec>()) {
        continue;
      }
      for (auto& item : entry.items<MMItemVec>()) {
        const auto& state = item.state();
        const auto item_identity = state.mm_item_index();
        if (!item_identity.has_value()) {
          continue;
        }
        const int32_t seq_index = state.seq_index();
        CHECK(seq_index >= 0 &&
              static_cast<size_t>(seq_index) < sequence_attach_ids.size());
        const std::string& attach_id = sequence_attach_ids[seq_index];
        // Items are scheduled in increasing index order, so the earliest one
        // seen here bounds every item the request already moved past.
        auto [earliest, inserted] =
            earliest_item.try_emplace(attach_id, *item_identity);
        if (!inserted) {
          earliest->second = std::min(earliest->second, *item_identity);
        }
        const size_t cached_index = requested_index++;
        CHECK_LT(cached_index, cached_rebuilt.size());
        CHECK(requested[cached_index].attach_id == attach_id &&
              requested[cached_index].mm_item_index == *item_identity);
        const std::optional<torch::Tensor>& rebuilt =
            cached_rebuilt[cached_index];
        if (!rebuilt.has_value()) {
          continue;
        }
        item.mutable_data()[get_embedding_key(item.type())] = *rebuilt;
        // Earlier chunks of the same item reuse the same entry.
        if (state.schedule_data().end_pos == state.token_pos().length) {
          completed.emplace_back(attach_id, *item_identity);
        }
      }
    }
    CHECK_EQ(requested_index, cached_rebuilt.size());
    received_embeddings_.retire(completed, earliest_item);
    // EncoderExecutor gathers the scheduled tensors from these entries.
    mm_data.batch(std::move(entries), /*materialize_tensors=*/false);
  }
  // A sequence past prefill never reads another multimodal item. A prefill
  // chunk can still fall between two items of the same request, so it waits
  // for the bound that the next item establishes.
  const auto& is_prefilling = input.input_params.execution_batch.is_prefilling;
  std::vector<std::string> release_all_attach_ids;
  release_all_attach_ids.reserve(sequence_attach_ids.size());
  for (size_t seq_index = 0; seq_index < sequence_attach_ids.size();
       ++seq_index) {
    if (seq_index < is_prefilling.size() && is_prefilling[seq_index] != 0) {
      continue;
    }
    const std::string& attach_id = sequence_attach_ids[seq_index];
    if (attach_id.empty() || earliest_item.contains(attach_id)) {
      continue;
    }
    release_all_attach_ids.emplace_back(attach_id);
  }
  pool->release_unconsumed_shards_batch(earliest_item, release_all_attach_ids);
}

std::vector<torch::Tensor> VLMWorkerImpl::rebuild_received_embeddings(
    std::span<const EmbeddingReceivePool::Shard> shards) {
  if (shards.empty()) {
    return {};
  }
  ProcessGroup* group = context_.get_parallel_args().embedding_shard_group_;
  CHECK(group != nullptr) << "embedding shard group is not initialized";
  return rebuild_received_embedding_shards(
      shards, [group](const torch::Tensor& contribution) {
        return group->allgather_base_sync(contribution);
      });
}

bool VLMWorkerImpl::init_model(ModelContext& context) {
  CHECK(model_ == nullptr) << "Model is already initialized.";

  // initialize model
  context.set_encoder_embedding_mode(false);
  model_ = create_vlm_model(context);
  CHECK(model_ != nullptr) << "Failed to create model.";
  model_executor_ = std::make_unique<Executor>(
      model_.get(), context.get_model_args(), device_, options_);
  model_executor_->set_dp_process_group(
      context.get_parallel_args().dp_local_process_group_);
  if (!options_.is_draft_engine()) {
    const bool supported = model_->cache_multimodal_embeddings();
    report_encoder_cache_init(
        parallel_args_.rank(),
        /*independent=*/false,
        supported ? options_.encoder_cache_bytes() : 0,
        supported && options_.vlm_encoder_host_cache_enabled(),
        options_.enable_kvcache_store());
  }
  return true;
}

std::optional<ForwardOutput> VLMWorkerImpl::step(const ForwardInput& input) {
#if defined(USE_NPU)
  if (::xllm::LoadConfig::get_instance().enable_manual_loader()) {
    if (enable_schedule_overlap()) {
      SET_ATB_EXECUTE_STREAM(compute_stream_, device_, context_);
      input.wait_for_metadata(*compute_stream_);
      return step_internal(input, ForwardSyncPolicy::LEGACY);
    }
    bind_current_atb_stream();
  }
#endif
  std::unique_ptr<Stream> stream = device_.current_stream();
  input.wait_for_metadata(*stream);
  return step_internal(input, ForwardSyncPolicy::LEGACY);
}

std::vector<std::vector<int32_t>> VLMWorkerImpl::get_prompt_lookup_hints() {
  auto* python_model = dynamic_cast<PyCausalLM*>(model_.get());
  if (python_model == nullptr) {
    return {};
  }
  pybind11::gil_scoped_acquire gil;
  pybind11::object top_model = python_model->python_model();
  if (!pybind11::hasattr(top_model, "get_prompt_lookup_hints")) {
    return {};
  }
  return top_model.attr("get_prompt_lookup_hints")()
      .cast<std::vector<std::vector<int32_t>>>();
}

std::optional<ForwardOutput> VLMWorkerImpl::step_internal(
    const ForwardInput& input,
    ForwardSyncPolicy sync_policy,
    bool record_ready_event) {
  Timer timer;
  auto kv_transfers = std::make_shared<KVTransferCompletion>();
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU) || \
    defined(USE_MUSA)
  std::shared_ptr<KVPushSynchronizerImpl> layer_synchronizer;
#endif
  std::unique_ptr<Stream> push_stream = device_.current_stream();
  bool push_finished = false;
  bool push_aborted = false;
  const std::vector<std::string> canonical_request_ids =
      canonical_transfer_request_ids(input.transfer_kv_infos);

  // Install cleanup before starting PUSH: startup and model execution can both
  // throw after a transfer has begun waiting for layer events. The current
  // stream must stop using those events before abort wakes the transfer.
  auto abort_push = [&]() {
    if (push_aborted) {
      return;
    }
    push_aborted = true;
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU) || \
    defined(USE_MUSA)
    if (layer_synchronizer) {
      CHECK_EQ(push_stream->synchronize(), 0);
      layer_synchronizer->abort();
    }
#endif
  };
  const auto& parallel_args = context_.get_parallel_args();
  const bool skip_non_last_cp_push =
      Platform::is_cp_kv_complete_on_last_rank(
          parallel_args.cp_size(), parallel_args.kv_split_size_effective()) &&
      parallel_args.cp_rank() != parallel_args.cp_size() - 1;
  auto fail_aborted_push = [&]() {
    abort_push();
    if (options_.kv_cache_transfer_mode() == "PUSH" && !skip_non_last_cp_push &&
        !canonical_request_ids.empty()) {
      KVTransferTaskResult result;
      result.request_ids = canonical_request_ids;
      result.error_code = KVTransferErrorCode::FAILED;
      kv_transfers->add(folly::makeSemiFuture(std::vector<KVTransferTaskResult>{
                            std::move(result)}),
                        canonical_request_ids);
    }
  };
  ScopeGuard push_guard([&]() {
    if (!push_finished) {
      abort_push();
      // Drain real writes before input/block ownership can leave this frame.
      // Do not enter cross-rank collectives while propagating an exception.
      kv_transfers->wait();
    }
  });
  if (options_.kv_cache_transfer_mode() == "PUSH" && !skip_non_last_cp_push &&
      !input.transfer_kv_infos.empty()) {
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU) || \
    defined(USE_MUSA)
#if defined(USE_NPU)
    layer_synchronizer = std::make_shared<NPULayerSynchronizerImpl>(
        context_.get_model_args().n_layers());
#elif defined(USE_MLU)
    layer_synchronizer = std::make_shared<MLULayerSynchronizerImpl>(
        context_.get_model_args().n_layers());
#elif defined(USE_DCU)
    layer_synchronizer = std::make_shared<DCULayerSynchronizerImpl>(
        context_.get_model_args().n_layers());
#elif defined(USE_MUSA)
    layer_synchronizer = std::make_shared<MUSALayerSynchronizer>(
        context_.get_model_args().n_layers());
#endif
    CHECK(kv_cache_transfer_ != nullptr);
    const_cast<ModelInputParams&>(input.input_params)
        .parallel.layer_synchronizer = layer_synchronizer;
    kv_transfers->add(
        kv_cache_transfer_->push_kv_blocks_async(input.transfer_kv_infos,
                                                 context_.get_parallel_args(),
                                                 layer_synchronizer,
                                                 is_spec_draft_),
        canonical_request_ids);
#else
    LOG(FATAL) << "VLM KV PUSH requires a supported transfer platform";
#endif
  }
  auto finish_push = [&]() {
    KvPushFailureIds failures =
        finalize_local_kv_push_failures(*kv_transfers,
                                        canonical_request_ids,
                                        options_.kv_cache_transfer_mode(),
                                        options_.instance_role());
    push_finished = true;
    return failures;
  };
  auto finalize_forward_output = [&](ForwardOutput output) -> ForwardOutput {
    if (sync_policy == ForwardSyncPolicy::NO_SYNC) {
      if (enable_schedule_overlap()) {
        if (kv_transfers->has_pending() ||
            (options_.kv_cache_transfer_mode() == "PUSH" &&
             !skip_non_last_cp_push && !canonical_request_ids.empty())) {
          output.pending_kv_transfers.push_back(PendingKVTransfer{
              std::move(kv_transfers),
              canonical_request_ids,
              options_.kv_cache_transfer_mode(),
              options_.instance_role(),
          });
          push_finished = true;
        }
      } else {
        KvPushFailureIds push_failures = finish_push();
        output.failed_request_ids = std::move(push_failures.failed_request_ids);
        output.unsafe_request_ids = std::move(push_failures.unsafe_request_ids);
      }
      output.retained_inputs.emplace_back(
          std::make_shared<ForwardInput>(input));
      if (record_ready_event && enable_schedule_overlap()) {
        output.ready_event = record_current_stream_event(device_);
      }
      return output;
    }

    KvPushFailureIds push_failures = finish_push();
    output.failed_request_ids = std::move(push_failures.failed_request_ids);
    output.unsafe_request_ids = std::move(push_failures.unsafe_request_ids);
    int32_t ret = device_.synchronize_default_stream();
    CHECK_EQ(ret, 0) << "synchronize_default_stream failed";
    COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());
    DeviceMonitor::get_instance().update_active_activation_memory(
        device_.index());
    return output;
  };
  const bool empty_shard =
      input.input_params.meta.num_sequences == 0 &&
      (!input.token_ids.defined() || input.token_ids.numel() == 0);
  if (empty_shard) {
    fail_aborted_push();
    ForwardOutput output;
    KvPushFailureIds failures = finish_push();
    output.failed_request_ids = std::move(failures.failed_request_ids);
    output.unsafe_request_ids = std::move(failures.unsafe_request_ids);
    return output;
  }

  // Checked before forward because an encoder cache hit can also embed items.
  const bool reads_received_embeddings =
      holds_received_embeddings(input.input_params.multimodal.mm_data);
  // TODO guojinrong, to adapt multi stream parallel later
  // call model executor forward to get hidden states
  input.input_params.multimodal.image_encode_timing =
      sync_policy == ForwardSyncPolicy::LEGACY
          ? MultiModalInput::ImageEncodeTiming::DEVICE_IF_READY
          : MultiModalInput::ImageEncodeTiming::HOST;
  input.input_params.multimodal.encoder_metrics_owner =
      is_driver() && !options_.is_draft_engine();
  input.input_params.multimodal.encoder_rank = parallel_args_.rank();
  if (hierarchy_kv_cache_transfer_) {
    input.input_params.multimodal.encoder_host_cache =
        hierarchy_kv_cache_transfer_->encoder_host_cache();
    input.input_params.multimodal.encoder_group = parallel_args_.tp_cp_group_;
    input.input_params.multimodal.encoder_device = &device_.unwrap();
    input.input_params.multimodal.encoder_embedding_dim =
        embedding_dim(context_.get_model_args()).value_or(0);
  }
  const auto can_use_precomputed_verify_greedy =
      [&](const torch::Tensor& selected_idxes, int64_t num_rows) -> bool {
#if defined(USE_MUSA)
    const auto& sp = input.sampling_params;
    if (!Platform::is_musa() || is_spec_draft_ ||
        !input.input_params.has_verification_queries() ||
        sp.sampling_mode != SamplingMode::GREEDY || sp.logprobs ||
        sp.use_beam_search || sp.is_embeddings ||
        sp.frequency_penalties.defined() || sp.presence_penalties.defined() ||
        sp.repetition_penalties.defined() || sp.filter_mask.defined() ||
        sp.filter_bitmask.defined() || !selected_idxes.defined() ||
        selected_idxes.dim() != 1 || selected_idxes.numel() <= 0 ||
        selected_idxes.numel() != num_rows ||
        !input.input_params.meta.selected_token_idxes_is_identity ||
        !selected_idxes.is_same(input.sampling_params.selected_token_idxes)) {
      return false;
    }
    const bool sample_idxes_ok =
        !sp.sample_idxes.defined() ||
        sp.sample_idxes.numel() == selected_idxes.numel();
    if (!input.skip_sampling_for_logits_only) {
      return sample_idxes_ok;
    }
    return options_.enable_speculative_decode() &&
           !sp.logprob_token_ids.defined() && sp.sample_idxes.defined() &&
           sp.sample_idxes.numel() == selected_idxes.numel() &&
           input.json_object_states.empty() &&
           options_.synthetic_acceptance_rates().empty();
#else
    (void)selected_idxes;
    (void)num_rows;
    return false;
#endif
  };
#if defined(USE_MUSA)
  input.input_params.meta.precompute_verify_greedy = false;
  if (input.sampling_params.selected_token_idxes.defined() &&
      input.token_ids.defined() && input.token_ids.dim() >= 1) {
    const int64_t num_rows = input.token_ids.size(0);
    const torch::Tensor pre_idxes = choose_lm_head_selected_token_idxes(
        input.sampling_params.selected_token_idxes,
        input.input_params,
        context_.get_parallel_args(),
        num_rows,
        input.token_ids.device());
    input.input_params.meta.precompute_verify_greedy =
        can_use_precomputed_verify_greedy(pre_idxes, num_rows);
  }
#endif
  auto model_output = model_executor_->forward(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  const auto image_encode_stats =
      std::move(input.input_params.multimodal.image_encode_stats);
  ScopeGuard log_image_encode([&image_encode_stats] {
    if (image_encode_stats) {
      image_encode_stats->log();
    }
  });
  if (!model_output.hidden_states.defined()) {
    fail_aborted_push();
    KvPushFailureIds failures = finish_push();
    if (!reads_received_embeddings) {
      if (failures.failed_request_ids.empty()) {
        return std::nullopt;
      }
      return make_failed_output(std::move(failures.failed_request_ids),
                                std::move(failures.unsafe_request_ids));
    }

    ForwardOutput completed;
    completed.failed_request_ids = std::move(failures.failed_request_ids);
    completed.unsafe_request_ids = std::move(failures.unsafe_request_ids);
    if (sync_policy != ForwardSyncPolicy::NO_SYNC) {
      CHECK_EQ(device_.current_stream()->synchronize(), 0);
      return completed;
    }
    // The input copy keeps received embedding aliases alive until the
    // collector observes ready_event.
    completed.retained_inputs.emplace_back(
        std::make_shared<ForwardInput>(input));
    completed.ready_event = record_current_stream_event(device_);
    return completed;
  }
  if (model_output.verified_next_tokens.defined()) {
    ForwardOutput output;
    output.encoder_traces =
        std::move(input.input_params.multimodal.encoder_traces);
    output.hidden_layout = model_output.hidden_layout;
    output.sample_output.next_tokens =
        std::move(model_output.verified_next_tokens);
    output.sample_output.embeddings =
        std::move(model_output.verified_embeddings);
    output.sample_output.logprobs = std::move(model_output.verified_logprobs);
    output.sample_output.top_logprobs =
        std::move(model_output.verified_top_logprobs);
    output.sample_output.top_tokens =
        std::move(model_output.verified_top_tokens);
    output.has_verified_sample_output = true;
    output.do_sample = input.sampling_params.do_sample;
    output.logprobs = input.sampling_params.logprobs;
    output.max_top_logprobs = input.sampling_params.max_top_logprobs;
    return finalize_forward_output(std::move(output));
  }
  auto& sampling_params = input.sampling_params;
  const bool has_aux_hidden_states = model_output.aux_hidden_states.defined();
  torch::Tensor logits;
  torch::Tensor lm_head_selected_token_idxes;
  torch::Tensor selected_hidden_from_lm_head;
  torch::Tensor selected_aux_hidden;
  torch::Tensor selected_hidden_for_target_cache;
  torch::Tensor fast_greedy_next_tokens;
  torch::Tensor fast_topk_next_tokens;
  if (sampling_params.selected_token_idxes.defined()) {
    lm_head_selected_token_idxes = choose_lm_head_selected_token_idxes(
        sampling_params.selected_token_idxes,
        input.input_params,
        context_.get_parallel_args(),
        model_output.hidden_states.size(0),
        model_output.hidden_states.device());
    const bool is_decode_step =
        input.input_params.meta.batch_forward_type.is_decode();
    const bool is_verify_or_decode_step =
        is_decode_step || input.input_params.has_verification_queries() ||
        input.input_params.dsv41_tree_verify;
    const bool is_target_prefill = !is_verify_or_decode_step && !is_spec_draft_;
#if defined(USE_MUSA)
    if (is_target_prefill && util::is_deepseek_v41_model_type(
                                 context_.get_model_args().model_type())) {
      lm_head_selected_token_idxes = remap_dsv41_prefill_tail_selected_idxes(
          lm_head_selected_token_idxes,
          input.input_params,
          context_.get_model_args().window_size(),
          model_output.hidden_states.size(0));
    }
#endif
    const bool is_fast_tree_verify =
        input.input_params.dsv41_tree_verify && Platform::is_musa();
    const bool sample_idxes_compatible =
        !sampling_params.sample_idxes.defined() ||
        sampling_params.sample_idxes.numel() ==
            lm_head_selected_token_idxes.numel();
    const bool can_zero_ag_greedy =
        !is_spec_draft_ &&
        (!options_.enable_speculative_decode() || !is_verify_or_decode_step ||
         Platform::is_musa()) &&
        (!input.skip_sampling_for_logits_only || is_fast_tree_verify) &&
        sampling_params.sampling_mode == SamplingMode::GREEDY &&
        !sampling_params.logprobs && !sampling_params.use_beam_search &&
        !sampling_params.is_embeddings && sample_idxes_compatible &&
        !sampling_params.filter_bitmask.defined() &&
        !sampling_params.filter_mask.defined() &&
        !sampling_params.frequency_penalties.defined() &&
        !sampling_params.presence_penalties.defined() &&
        !sampling_params.repetition_penalties.defined();
    bool used_precomputed_greedy = false;
    const bool precomputed_greedy_ready =
        model_output.precomputed_greedy_tokens.defined() &&
        model_output.precomputed_greedy_tokens.dim() == 1 &&
        is_verify_or_decode_step && has_aux_hidden_states &&
        lm_head_selected_token_idxes.numel() ==
            model_output.precomputed_greedy_tokens.size(0) &&
        can_use_precomputed_verify_greedy(lm_head_selected_token_idxes,
                                          model_output.hidden_states.size(0));
    if (can_zero_ag_greedy) {
      if (precomputed_greedy_ready) {
        fast_greedy_next_tokens = model_output.precomputed_greedy_tokens;
        used_precomputed_greedy = true;
      } else {
        fast_greedy_next_tokens =
            model_->greedy_tokens(model_output.hidden_states,
                                  lm_head_selected_token_idxes,
                                  selected_hidden_from_lm_head);
      }
    } else {
      if ((Platform::is_npu() || Platform::is_musa()) &&
          options_.enable_speculative_decode()) {
#if defined(USE_MUSA)
        if (precomputed_greedy_ready) {
          fast_greedy_next_tokens = model_output.precomputed_greedy_tokens;
          used_precomputed_greedy = true;
        }
#endif
        if (!fast_greedy_next_tokens.defined()) {
          fast_greedy_next_tokens =
              try_mtp_greedy_tokens(input,
                                    model_output.hidden_states,
                                    lm_head_selected_token_idxes,
                                    selected_hidden_from_lm_head);
        }
      }
      if (!fast_greedy_next_tokens.defined()) {
        const bool can_fast_topk_sampling =
            Platform::is_musa() &&
            util::is_deepseek_v41_model_type(
                context_.get_model_args().model_type()) &&
            !is_spec_draft_ && !input.skip_sampling_for_logits_only &&
            !sampling_params.logprobs && !sampling_params.use_beam_search &&
            !sampling_params.is_embeddings &&
            !sampling_params.logprob_token_ids.defined() &&
            !sampling_params.filter_bitmask.defined() &&
            !sampling_params.filter_mask.defined() && sample_idxes_compatible &&
            sampling_params.top_k.defined() &&
            sampling_params.all_valid_small_topk &&
            sampling_params.max_top_k >= 1 &&
            sampling_params.max_top_k <= 256 &&
            sampling_params.do_sample.defined();
        if (can_fast_topk_sampling) {
          const bool identity_verify_rows =
              is_verify_or_decode_step && has_aux_hidden_states &&
              lm_head_selected_token_idxes.defined() &&
              lm_head_selected_token_idxes.numel() ==
                  model_output.hidden_states.size(0);
          const torch::Tensor fast_topk_idxes =
              identity_verify_rows ? torch::Tensor()
                                   : lm_head_selected_token_idxes;
          torch::Tensor fast_sparse_target_ids;
          torch::Tensor fast_sparse_target_probs;
          if (!model_->fast_topk_sample(model_output.hidden_states,
                                        fast_topk_idxes,
                                        sampling_params,
                                        sampling_params.max_top_k,
                                        selected_hidden_from_lm_head,
                                        fast_topk_next_tokens,
                                        fast_sparse_target_ids,
                                        fast_sparse_target_probs)) {
            fast_topk_next_tokens = torch::Tensor();
          }
        }
      }
    }
    if (options_.enable_speculative_decode()) {
      if (fast_greedy_next_tokens.defined()) {
        logits = torch::empty({fast_greedy_next_tokens.size(0), 0},
                              model_output.hidden_states.options());
      } else if (fast_topk_next_tokens.defined()) {
        logits = torch::empty({fast_topk_next_tokens.size(0), 0},
                              model_output.hidden_states.options());
      } else {
        logits = model_->logits(model_output.hidden_states,
                                lm_head_selected_token_idxes,
                                selected_hidden_from_lm_head);
      }
      if (has_aux_hidden_states && is_target_prefill && Platform::is_npu()) {
        // The draft consumes all residual streams, not the LM head input.
        selected_hidden_for_target_cache = select_hidden_rows(
            model_output.aux_hidden_states, lm_head_selected_token_idxes);
      } else if (has_aux_hidden_states && !is_target_prefill) {
        const bool zero_copy_aux_ready =
            used_precomputed_greedy || fast_topk_next_tokens.defined();
        if (zero_copy_aux_ready && is_verify_or_decode_step &&
            lm_head_selected_token_idxes.numel() ==
                model_output.aux_hidden_states.size(0)) {
          selected_aux_hidden = model_output.aux_hidden_states;
        } else {
          selected_aux_hidden = select_hidden_rows(
              model_output.aux_hidden_states, lm_head_selected_token_idxes);
        }
      } else if (selected_hidden_from_lm_head.defined()) {
        selected_hidden_for_target_cache = selected_hidden_from_lm_head;
      } else if (!input.input_params.meta.batch_forward_type.is_decode() &&
                 !is_spec_draft_) {
        selected_hidden_for_target_cache = select_hidden_rows(
            model_output.hidden_states, lm_head_selected_token_idxes);
      }
    } else if (fast_greedy_next_tokens.defined()) {
      logits = torch::empty({fast_greedy_next_tokens.size(0), 0},
                            model_output.hidden_states.options());
    } else if (fast_topk_next_tokens.defined()) {
      logits = torch::empty({fast_topk_next_tokens.size(0), 0},
                            model_output.hidden_states.options());
    } else {
      logits = model_->logits(model_output.hidden_states,
                              lm_head_selected_token_idxes);
    }
  }

  if (!enable_schedule_overlap() && !driver_ && !dp_driver_ &&
      !options_.enable_speculative_decode()) {
    if (sync_policy == ForwardSyncPolicy::LEGACY) {
      auto ret = device_.synchronize_default_stream();
      (void)ret;
    }
    auto failures = finish_push();
    if (!failures.failed_request_ids.empty()) {
      return make_failed_output(std::move(failures.failed_request_ids),
                                std::move(failures.unsafe_request_ids));
    }
    return std::nullopt;
  }

  ForwardOutput output;
  output.encoder_traces =
      std::move(input.input_params.multimodal.encoder_traces);
  if (sampling_params.selected_token_idxes.defined()) {
    if (fast_greedy_next_tokens.defined()) {
      output.sample_output.next_tokens = fast_greedy_next_tokens;
      if (!input.skip_sampling_for_logits_only) {
        synchronize_sampled_tokens_for_schedule_overlap(
            output.sample_output.next_tokens, sampling_params);
      }
    } else if (fast_topk_next_tokens.defined()) {
      output.sample_output.next_tokens = std::move(fast_topk_next_tokens);
      if (!input.skip_sampling_for_logits_only) {
        synchronize_sampled_tokens_for_schedule_overlap(
            output.sample_output.next_tokens, sampling_params);
      }
    } else if (!input.skip_sampling_for_logits_only) {
      output.sample_output = sample(logits, sampling_params);
      synchronize_sampled_tokens_for_schedule_overlap(
          output.sample_output.next_tokens, sampling_params);
    }
    output.logits = logits;
    COUNTER_ADD(execution_latency_seconds_sampling, timer.elapsed_seconds());

    // carry over the sampling params
    output.do_sample = sampling_params.do_sample;
    output.logprobs = sampling_params.logprobs;
    output.max_top_logprobs = sampling_params.max_top_logprobs;
  }
  // Keep CTC side outputs independently of the encoder embedding cache.
  // Restore outputs by key for audio items carried in this step.
  auto& mm_data = input.input_params.multimodal.mm_data;
  if (mm_data.valid() && mm_data.has(MMType::AUDIO)) {
    MMSideOutputCacheVisitor cache_visitor(mm_side_output_cache_);
    mm_data.foreach (static_cast<MMData::IVisitor&>(cache_visitor));
    MMSideOutputCollectVisitor ctc_output(
        input.input_params.meta.num_sequences);
    mm_data.foreach (static_cast<MMData::IVisitor&>(ctc_output));
    output.sample_output.mm_dict_vec = ctc_output.finish();
  }

  if (options_.enable_speculative_decode()) {
    const torch::Tensor& embeddings =
        get_hidden_states_for_drafter(model_output);
    if (!input.input_params.meta.batch_forward_type.is_decode() &&
        !is_spec_draft_) {
      output.sample_output.embeddings = embeddings;
      output.hidden_layout = std::move(model_output.hidden_layout);
      if (selected_hidden_for_target_cache.defined()) {
        output.sample_output.selected_embeddings =
            selected_hidden_for_target_cache;
      }
    } else if (sampling_params.selected_token_idxes.defined()) {
      if (selected_aux_hidden.defined()) {
        output.sample_output.embeddings = selected_aux_hidden;
      } else if (selected_hidden_from_lm_head.defined()) {
        output.sample_output.embeddings = selected_hidden_from_lm_head;
      } else {
        output.sample_output.embeddings =
            select_hidden_rows(embeddings, lm_head_selected_token_idxes);
      }
    }
  }

  return finalize_forward_output(std::move(output));
}

std::optional<ForwardOutput> VLMWorkerImpl::step_for_schedule_overlap(
    ForwardInput& input) {
  if (has_linear_attention_layers(context_.get_model_args())) {
    c10::StreamGuard state_guard = compute_stream_->set_stream_guard();
    prepare_linear_state_cache(input.input_params);
  }
  return execute_no_sync_on_stream(input, *compute_stream_);
}

ForwardInput
VLMWorkerImpl::update_input_by_last_step_output_for_schedule_overlap(
    ForwardInput& input) {
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  CHECK(compute_stream_->wait_event(last_step_output_.ready_event))
      << "failed to wait last step output ready event";
  // Order replace_token's in-place token_ids rewrite after the async H2D that
  // fills token_ids on prepare_stream_.
  input.wait_for_metadata(*compute_stream_);
  return WorkerImpl::update_input_by_last_step_output_for_schedule_overlap(
      input);
}

}  // namespace xllm
