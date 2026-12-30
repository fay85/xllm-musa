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

#include "framework/kv_cache_transfer/mooncake_kv_cache_transfer.h"

#include <folly/ScopeGuard.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstdlib>
#include <deque>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <unordered_set>

#include "absl/strings/str_join.h"
#include "common/global_flags.h"
#include "common/metrics.h"
#include "core/framework/config/disagg_pd_config.h"
#include "framework/kv_cache/cache_layout_builder.h"
#include "framework/kv_cache/deepseek_v4_cache_geometry.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "framework/kv_cache_transfer/push_route.h"
#include "framework/parallel_state/linear_attention_parallel.h"
#include "platform/platform.h"
#include "util/log_field.h"
#include "util/net.h"
#include "util/utils.h"
#include "util/uuid.h"

namespace xllm {

namespace {

std::string join_log_ids(const std::vector<std::string>& ids) {
  return absl::StrJoin(ids, ",", [](std::string* out, const std::string& id) {
    append_log_field(*out, id);
  });
}

// A merged transfer contributes once per worker and destination. Pre-submit
// rejection has no observed submission interval and must not add a zero.
void observe_transfer_span(const MooncakeTransferEngine::MoveObservation& obs,
                           const char* direction) {
  if (!obs.first_submit) {
    return;
  }
  using Micros = std::chrono::microseconds;
  MULTI_HISTOGRAM_OBSERVE(
      pd_kv_first_submit_wait_microseconds,
      direction,
      std::chrono::duration_cast<Micros>(*obs.first_submit - obs.started)
          .count());
  MULTI_HISTOGRAM_OBSERVE(pd_kv_submit_span_microseconds,
                          direction,
                          std::chrono::duration_cast<Micros>(
                              obs.last_submission_end - *obs.first_submit)
                              .count());
}

// Log confirmed bytes per worker and destination, including partial success.
// Shared PUSH members refer to the same bytes.
void log_transfer(
    const MooncakeTransferEngine::MoveObservation& obs,
    const char* mode,
    const std::string& peer,
    const char* identity_key,
    const std::string& encoded_identity,
    bool success,
    bool draft = false,
    std::optional<std::string> encoded_reservations = std::nullopt) {
  using Micros = std::chrono::microseconds;
  std::ostringstream line;
  line << "event=pd_kv_transfer mode=" << mode
       << " peer=" << encode_log_field(peer) << " " << identity_key << "="
       << encoded_identity << " draft=" << draft
       << " result=" << (success ? "success" : "failed")
       << " completed_bytes=" << obs.completed_bytes;
  if (encoded_reservations.has_value()) {
    line << " reservation_ids=" << *encoded_reservations;
  }
  if (obs.first_submit) {
    line << " wait_to_first_submit_us="
         << std::chrono::duration_cast<Micros>(*obs.first_submit - obs.started)
                .count()
         << " first_submit_to_last_end_us="
         << std::chrono::duration_cast<Micros>(obs.last_submission_end -
                                               *obs.first_submit)
                .count()
         << " submit_to_completion_total_us="
         << std::chrono::duration_cast<Micros>(obs.submitted_time).count();
  }
  if (!success) {
    line << " failure_stage="
         << (obs.failure_stage ? obs.failure_stage : "transport");
  }
  LOG(INFO) << line.str();
}

std::string get_merge_key(const uint64_t dst_cluster_id,
                          const std::string& dst_addr) {
  return std::to_string(dst_cluster_id) + "_" + dst_addr;
}

std::vector<KVCacheTensor> get_mooncake_tensors(const KVCache& cache) {
  return cache.get_cache_tensors();
}

void append_mappings(std::vector<KVTransferMapping>& dst,
                     const std::vector<KVTransferMapping>& src) {
  for (const KVTransferMapping& src_mapping : src) {
    auto it = std::find_if(dst.begin(),
                           dst.end(),
                           [&src_mapping](const KVTransferMapping& mapping) {
                             return mapping.group_id == src_mapping.group_id;
                           });
    if (it == dst.end()) {
      dst.emplace_back(src_mapping);
      continue;
    }
    it->local_ids.insert(it->local_ids.end(),
                         src_mapping.local_ids.begin(),
                         src_mapping.local_ids.end());
    it->remote_ids.insert(it->remote_ids.end(),
                          src_mapping.remote_ids.begin(),
                          src_mapping.remote_ids.end());
  }
}

void merge_kv_info(
    std::unordered_map<std::string, KVCacheTransfer::KVCacheInfo>&
        merged_kv_infos,
    std::unordered_map<std::string, std::unordered_set<std::string>>&
        seen_request_ids,
    const TransferKVInfo& info,
    const int32_t dst_rank) {
  uint64_t dst_cluster_id = info.remote_instance_info.cluster_ids[dst_rank];
  const std::string& dst_addr = info.remote_instance_info.addrs[dst_rank];
  std::string key = get_merge_key(dst_cluster_id, dst_addr);

  auto it = merged_kv_infos.find(key);
  if (it == merged_kv_infos.end()) {
    KVCacheTransfer::KVCacheInfo kv_info;
    kv_info.dst_cluster_id = dst_cluster_id;
    kv_info.dst_addr = dst_addr;
    append_mappings(kv_info.mappings, info.mappings);
    append_unique_request_id(
        seen_request_ids, key, kv_info.request_ids, info.request_id);
    kv_info.reservation_ids.push_back(info.reservation_id);
    merged_kv_infos.emplace(key, std::move(kv_info));
    return;
  }

  append_mappings(it->second.mappings, info.mappings);
  const auto members = it->second.request_ids.size();
  append_unique_request_id(
      seen_request_ids, key, it->second.request_ids, info.request_id);
  if (members != it->second.request_ids.size()) {
    it->second.reservation_ids.push_back(info.reservation_id);
  }
}

}  // namespace

// ============================================================================
// MooncakeKVCacheTransferBase
// ============================================================================

MooncakeKVCacheTransferBase::MooncakeKVCacheTransferBase(
    const int32_t device_id,
    const uint16_t listen_port,
    const torch::Device& device,
    std::unique_ptr<MooncakeTransferEngine> engine)
    : device_id_(device_id),
      device_(device),
      listen_port_(listen_port),
      mooncake_te_(std::move(engine)) {
  std::string instance_ip = net::get_local_ip_addr();
  cluster_id_ = net::convert_ip_port_to_uint64(instance_ip, listen_port_);
  ShortUUID uuid;
  incarnation_id_ = uuid.random();
}

void MooncakeKVCacheTransferBase::initialize(int32_t device_id) {
  (void)device_id;
  addr_ = mooncake_te_->initialize();
  // A failed transfer-engine init returns "" here -- most often because the
  // BRPC listen port is already bound by another rank process. Fail at the
  // source, where the cause is still known: letting the empty address through
  // reports it much later as "Failed to publish cache layout: cache layout
  // identity and compatibility fields are required", which blames the layout
  // fields and cost real debugging time on the 26000-port collision.
  CHECK(!addr_.empty()) << "Mooncake transfer engine failed to initialize "
                           "(listen port "
                        << listen_port_ << " may already be in use)";
}

void MooncakeKVCacheTransferBase::configure_cache_layout(
    const ParallelArgs& parallel_args,
    const ModelArgs& model_args,
    int32_t block_token_capacity,
    bool is_spec_draft,
    const LinearAttentionPolicy& linear_policy) {
  CHECK_GT(parallel_args.dp_size(), 0);
  CHECK_GT(parallel_args.cp_size(), 0);
  CHECK_GT(parallel_args.world_size(), 0);
  CHECK_EQ(parallel_args.world_size() % parallel_args.dp_size(), 0);
  CHECK_EQ(parallel_args.world_size() %
               (parallel_args.dp_size() * parallel_args.cp_size()),
           0);

  CacheRegistrationContext context;
  context.cache_namespace =
      is_spec_draft ? CacheNamespace::SPEC_DRAFT : CacheNamespace::MAIN;
  // The attention/model TP width. llm_engine.cpp derives the same value
  // independently as `dp_local_tp_size_ = dp_local_size_ / cp_size_`; the two
  // agree only by this arithmetic, so
  // MooncakeKVCacheTransferLayoutTest.PublishedTpWidthAndRankAlwaysAgree pins
  // the published (width, rank) pair for the settled shapes.
  const int32_t tp_size = parallel_args.world_size() / parallel_args.dp_size() /
                          parallel_args.cp_size();
  const int32_t rank_in_dp =
      parallel_args.rank() % (parallel_args.cp_size() * tp_size);
  context.coordinates.dp_rank =
      parallel_args.rank() / (parallel_args.cp_size() * tp_size);
  context.coordinates.dp_size = parallel_args.dp_size();
  context.coordinates.tp_rank = rank_in_dp % tp_size;
  context.coordinates.tp_size = tp_size;
  context.coordinates.cp_rank = rank_in_dp / tp_size;
  context.coordinates.cp_size = parallel_args.cp_size();
  context.coordinates.kv_split_rank = parallel_args.kv_split_rank();
  context.coordinates.kv_split_size = parallel_args.kv_split_size_effective();
  // Context parallelism leaves the full KV cache and recurrent state on the
  // last CP rank, which alone serves transfer as a CP1 worker.
  if (Platform::is_cp_kv_complete_on_last_rank(
          context.coordinates.cp_size, context.coordinates.kv_split_size)) {
    context.coordinates.cp_rank = 0;
    context.coordinates.cp_size = 1;
  }

  context.tensor_layout = make_cache_tensor_layout_context(
      parallel_args, model_args, block_token_capacity, linear_policy);
  const CacheTensorLayoutContext& tensor_layout = context.tensor_layout;
  context.layout_family =
      tensor_layout.head_major_layout ? "head_token_dim" : "token_head_dim";

  context.backend = Platform::type_str();
  std::ostringstream fingerprint;
  fingerprint << model_args.model_type() << ":" << model_args.n_layers() << ":"
              << tensor_layout.kv_head_count << ":" << model_args.head_dim()
              << ":" << tensor_layout.index_head_count;
  if (model_args.model_type() == "glm_loop" ||
      model_args.model_type() == "glm_loop_mtp") {
    // These formats use the same storage dtype and dimensions but different
    // bytes. Compare the format before either peer can transfer cache pages.
    fingerprint << "|glm_loop_latent:e4m3_block128_rounded_bf16";
  }
  if (util::is_deepseek_v4_model_type(model_args.model_type())) {
    const bool npu_dsv4 =
        !util::is_deepseek_v41_family_model_type(model_args.model_type()) &&
        Platform::is_npu();
    const int64_t kv_block_size = dsv4_kv_block_size(npu_dsv4);
    fingerprint << "|dsv4_compressed_geometry:" << kv_block_size << ":"
                << dsv4_physical_dim(kv_block_size, kDsv4C4CompressRatio) << ":"
                << dsv4_physical_dim(kv_block_size, kDsv4C128CompressRatio);
  }
  if (util::is_deepseek_v41_model_type(model_args.model_type())) {
    // V4.1 grouped pools: the kv-source layer list and the per-kv-source
    // compress ratios decide which layers own history and the fp32 compressor
    // state ring (KV_STATE/SCORE_STATE under SWA). Like the V4 physical dims
    // above they are model-config derived, so peers built from the same
    // weights agree; a peer running a different V4.1 layer plan now fails
    // pairing here with an explicit fingerprint mismatch instead of a
    // resource-semantics error at the first transfer.
    auto append_list = [&fingerprint](const char* name, const auto& values) {
      fingerprint << "|" << name << ":" << absl::StrJoin(values, ",");
      if (!values.empty()) {
        fingerprint << ",";
      }
    };
    append_list("dsv41_grouped_geometry", model_args.kv_source_layer_ids());
    append_list("dsv41_compress_ratios", model_args.compress_ratios());
    append_list("dsv41_engram_layers", model_args.engram_layer_ids());
    fingerprint << "|dsv41_engram_max_ngram_size:"
                << model_args.engram_max_ngram_size();
  }
  if (!is_spec_draft && uses_npu_compressed_kpool_tail(model_args)) {
    fingerprint << "|compressed_kpool_tail_fp32:" << model_args.index_head_dim()
                << ":" << model_args.index_kpool() << ":"
                << block_token_capacity;
  }
  context.fingerprint = fingerprint.str();
  context.cluster_id = cluster_id_;
  context.addr = addr_;
  context.listen_port = listen_port_;
  pending_registration_context_ = std::move(context);
}

void MooncakeKVCacheTransferBase::get_cache_info(uint64_t& cluster_id,
                                                 std::string& addr) {
  cluster_id = cluster_id_;
  addr = addr_;

  LOG(INFO) << "get_cache_info success, cluster_id=" << cluster_id_
            << ", addr=" << addr_;
}

bool MooncakeKVCacheTransferBase::link_clusters(
    const std::vector<uint64_t>& cluster_ids,
    const std::vector<std::string>& remote_addrs,
    const std::vector<uint16_t>& ports,
    std::string* error) {
  if (cluster_ids.size() != ports.size()) {
    if (error) {
      *error = "MoonCake link endpoint and port counts differ.";
    }
    LOG(ERROR) << "MoonCake link endpoint and port counts differ.";
    return false;
  }
  return mooncake_te_->link_sessions(cluster_ids, remote_addrs, error);
}

bool MooncakeKVCacheTransferBase::unlink_cluster(const uint64_t& cluster_id,
                                                 const std::string& remote_addr,
                                                 const uint16_t port,
                                                 bool force_flag) {
  LOG(INFO) << "unlink_cluster, cluster_id=" << cluster_id
            << ", remote_addr=" << remote_addr;

  return mooncake_te_->close_session(cluster_id, remote_addr);
}

// ============================================================================
// MooncakeKVCacheTransferDefault
// ============================================================================

MooncakeKVCacheTransferDefault::MooncakeKVCacheTransferDefault(
    const int32_t device_id,
    const uint16_t listen_port,
    const torch::Device& device,
    const std::string& model_type)
    : MooncakeKVCacheTransferBase(
          device_id,
          listen_port,
          device,
          std::make_unique<MooncakeTransferEngine>(listen_port, device)) {
  (void)model_type;
}

MooncakeKVCacheTransferDefault::MooncakeKVCacheTransferDefault(
    const int32_t device_id,
    const uint16_t listen_port,
    const torch::Device& device,
    const std::string& model_type,
    std::unique_ptr<MooncakeTransferEngine> engine)
    : MooncakeKVCacheTransferBase(device_id,
                                  listen_port,
                                  device,
                                  std::move(engine)) {
  (void)model_type;
}

void MooncakeKVCacheTransferDefault::register_kv_cache(
    std::vector<xllm::KVCache>& kv_caches,
    const KVCacheShape& kv_cache_shape,
    torch::ScalarType dtype) {
  const bool is_spec_draft = main_layout_.registered;
  CHECK(!is_spec_draft || !spec_layout_.registered)
      << "Spec draft kv cache is already registered.";

  const int64_t num_layers = static_cast<int64_t>(kv_caches.size());
  bool has_v_cache = true;
  if (!kv_caches.empty()) {
    torch::Tensor value_cache = kv_caches[0].get_v_cache();
    has_v_cache = value_cache.defined() && value_cache.numel() > 0;
  }

  (void)dtype;

  const int64_t ssm_checkpoint_stride =
      kv_cache_shape.linear_ssm_checkpoint_stride();
  const bool has_grouped_cache_layout =
      kv_cache_shape.has_grouped_cache_layout();
  if (pending_registration_context_.has_value()) {
    CacheTensorLayoutContext& tensor_layout =
        pending_registration_context_->tensor_layout;
    apply_cache_shape_layout(kv_cache_shape, &tensor_layout);
  }

  BufLayout layout;
  layout.num_layers = num_layers;
  layout.layers.resize(static_cast<size_t>(num_layers));
  if (is_spec_draft) {
    layout.offset = main_layout_.offset + main_layout_.total_buf_cnt;
  }
  std::vector<CacheTensorManifest> tensor_manifests;
  // Logical layers may alias a physical prefill slot. Assign one SDK buffer
  // id per allocation while preserving every logical layer's manifest entry.
  std::unordered_map<void*, std::pair<RegisteredBufferDesc, uint64_t>>
      physical_buffers;
  std::unordered_map<void*, int32_t> slot_id_by_first_ptr;
  std::vector<int32_t> layer_static_slot;
  std::vector<std::vector<int64_t>> slot_role_buf_ids;
  std::vector<int32_t> buf_id_to_role;
  std::unordered_map<void*, int64_t> registered_ptr_to_buf_id;
  if (!is_spec_draft) {
    layer_static_slot.resize(static_cast<size_t>(num_layers), -1);
  }
  for (int64_t layer_id = 0; layer_id < num_layers; ++layer_id) {
    const std::vector<KVCacheTensor> transfer_tensors =
        get_mooncake_tensors(kv_caches[static_cast<size_t>(layer_id)]);
    std::vector<RegisteredBufferDesc>& layer_buffers =
        layout.layers[static_cast<size_t>(layer_id)];
    layer_buffers.reserve(transfer_tensors.size());
    int32_t physical_slot_id = -1;
    if (!is_spec_draft && !transfer_tensors.empty()) {
      void* first_ptr = transfer_tensors.front().tensor.data_ptr();
      const auto [slot_it, slot_inserted] = slot_id_by_first_ptr.emplace(
          first_ptr, static_cast<int32_t>(slot_role_buf_ids.size()));
      physical_slot_id = slot_it->second;
      if (slot_inserted) {
        slot_role_buf_ids.emplace_back();
      }
      layer_static_slot[static_cast<size_t>(layer_id)] = physical_slot_id;
    }
    for (const KVCacheTensor& cache_tensor : transfer_tensors) {
      const torch::Tensor& tensor = cache_tensor.tensor;
      CHECK(tensor.defined() && tensor.numel() > 0)
          << "Mooncake cache tensor must be allocated, layer=" << layer_id
          << ", role=" << cache_tensor.role.to_string();
      CHECK_GT(tensor.dim(), 0);
      const int64_t physical_row_count = tensor.size(0);
      CHECK_GT(physical_row_count, 0);
      const int64_t rows_per_resource =
          uses_grouped_local_index_page(cache_tensor.role,
                                        has_grouped_cache_layout)
              ? 1
              : physical_rows_per_resource(
                    cache_tensor.role,
                    kv_cache_shape.replicated_block_pages(),
                    ssm_checkpoint_stride);
      CHECK_EQ(physical_row_count % rows_per_resource, 0)
          << "Cache tensor physical rows must be divisible by its logical "
             "resource geometry, role="
          << cache_tensor.role.to_string();
      const int64_t resource_count = physical_row_count / rows_per_resource;
      const uint64_t logical_bytes = static_cast<uint64_t>(tensor.nbytes());
      CHECK_EQ(logical_bytes % static_cast<uint64_t>(resource_count), 0);

      RegisteredBufferDesc desc{
          layout.offset + layout.total_buf_cnt,
          cache_tensor.role,
          cache_tensor.group_id,
          logical_bytes / static_cast<uint64_t>(resource_count)};
      const auto [physical, inserted] = physical_buffers.emplace(
          tensor.data_ptr(), std::make_pair(desc, logical_bytes));
      CHECK_EQ(physical->second.second, logical_bytes)
          << "Aliased KV buffers must have equal allocation sizes.";
      CHECK_EQ(physical->second.first.block_bytes, desc.block_bytes)
          << "Aliased KV buffers must have equal resource geometry.";
      desc.buf_id = physical->second.first.buf_id;
      if (inserted) {
        ++layout.total_buf_cnt;
      }
      const int64_t buffer_id = desc.buf_id;
      if (!is_spec_draft) {
        const int32_t role_val = static_cast<int32_t>(
            static_cast<KVCacheTensorRole::Value>(cache_tensor.role));
        CHECK_GE(role_val, 0);
        if (physical_slot_id >= 0) {
          auto& role_table =
              slot_role_buf_ids[static_cast<size_t>(physical_slot_id)];
          if (static_cast<size_t>(role_val) >= role_table.size()) {
            role_table.resize(static_cast<size_t>(role_val) + 1, -1);
          }
          role_table[static_cast<size_t>(role_val)] = buffer_id;
        }
        if (buffer_id >= static_cast<int64_t>(buf_id_to_role.size())) {
          buf_id_to_role.resize(static_cast<size_t>(buffer_id) + 1, -1);
        }
        buf_id_to_role[static_cast<size_t>(buffer_id)] = role_val;
        registered_ptr_to_buf_id.emplace(tensor.data_ptr(), buffer_id);
      }
      layer_buffers.emplace_back(std::move(desc));
      layout.group_ids.emplace(cache_tensor.group_id);
      if (pending_registration_context_.has_value()) {
        KVCacheTensor described_tensor = cache_tensor;
        std::string descriptor_error;
        CHECK(
            describe_cache_tensor(pending_registration_context_->tensor_layout,
                                  &described_tensor,
                                  &descriptor_error))
            << "Failed to describe cache tensor, layer=" << layer_id
            << ", role=" << cache_tensor.role.to_string() << ": "
            << descriptor_error;
        CHECK(described_tensor.shard_descriptor.has_value());
        CacheTensorManifest tensor_manifest;
        tensor_manifest.cache_namespace =
            pending_registration_context_->cache_namespace;
        tensor_manifest.layer_id = layer_id;
        tensor_manifest.role = static_cast<int32_t>(
            static_cast<KVCacheTensorRole::Value>(cache_tensor.role));
        tensor_manifest.group_id = cache_tensor.group_id;
        tensor_manifest.mooncake_buffer_id = buffer_id;
        tensor_manifest.scalar_type =
            static_cast<int32_t>(tensor.scalar_type());
        tensor_manifest.element_bytes = tensor.element_size();
        tensor_manifest.shape = tensor.sizes().vec();
        tensor_manifest.stride = tensor.strides().vec();
        tensor_manifest.storage_offset_bytes = 0;
        tensor_manifest.contiguous = tensor.is_contiguous();
        tensor_manifest.resource_count = static_cast<uint64_t>(resource_count);
        tensor_manifest.physical_rows_per_resource =
            static_cast<uint64_t>(rows_per_resource);
        tensor_manifest.resource_stride_bytes =
            static_cast<uint64_t>(tensor.stride(0)) * tensor.element_size() *
            static_cast<uint64_t>(rows_per_resource);
        tensor_manifest.buffer_bytes = static_cast<uint64_t>(tensor.nbytes());
        tensor_manifest.block_token_capacity =
            static_cast<uint64_t>(std::max<int64_t>(
                effective_block_token_capacity(
                    pending_registration_context_->tensor_layout, cache_tensor),
                0));
        tensor_manifest.explicit_resource_offsets = false;
        tensor_manifest.shard =
            std::move(described_tensor.shard_descriptor.value());
        tensor_manifests.emplace_back(std::move(tensor_manifest));
      }
    }
    CHECK(!layer_buffers.empty())
        << "No Mooncake cache tensor registered at layer " << layer_id;
  }
  layout.registered = true;

  if (!is_spec_draft) {
    num_layers_ = num_layers;
    has_v_cache_ = has_v_cache;
    main_layout_ = layout;
    main_layer_static_slot_ = std::move(layer_static_slot);
    main_slot_role_buf_ids_ = std::move(slot_role_buf_ids);
    main_buf_id_to_role_ = std::move(buf_id_to_role);
    main_registered_ptr_to_buf_id_ = std::move(registered_ptr_to_buf_id);
  } else {
    spec_layout_ = layout;
  }

  register_kv_cache_impl(kv_caches,
                         ssm_checkpoint_stride,
                         kv_cache_shape.replicated_block_pages(),
                         has_grouped_cache_layout);
  if (pending_registration_context_.has_value()) {
    publish_cache_layout(tensor_manifests, *pending_registration_context_);
    pending_registration_context_.reset();
  }
}

void MooncakeKVCacheTransferBase::publish_cache_layout(
    const std::vector<CacheTensorManifest>& tensor_manifests,
    const CacheRegistrationContext& registration_context) {
  CHECK(!tensor_manifests.empty());
  if (registration_context.cache_namespace == CacheNamespace::MAIN) {
    local_cache_layout_.tensors.clear();
    local_cache_layout_.draft_coordinates.reset();
    local_cache_layout_.schema_version = kCacheLayoutSchemaVersion;
    local_cache_layout_.incarnation_id = incarnation_id_;
    local_cache_layout_.fingerprint = registration_context.fingerprint;
    local_cache_layout_.backend = registration_context.backend;
    local_cache_layout_.layout_family = registration_context.layout_family;
    local_cache_layout_.cluster_id = registration_context.cluster_id;
    local_cache_layout_.addr = registration_context.addr;
    local_cache_layout_.listen_port = registration_context.listen_port;
    local_cache_layout_.coordinates = registration_context.coordinates;
  } else {
    CHECK(!local_cache_layout_.tensors.empty())
        << "Main cache layout must be published before SPEC_DRAFT.";
    CHECK_EQ(local_cache_layout_.backend, registration_context.backend);
    CHECK_EQ(local_cache_layout_.layout_family,
             registration_context.layout_family);
    // Worker coordinates describe the MAIN cache topology. SPEC_DRAFT tensors
    // carry their independent logical TP placement in each shard descriptor,
    // which permits a replicated TP1 MTP draft body beside a sharded target.
    if (registration_context.coordinates.tp_size >
        local_cache_layout_.coordinates.tp_size) {
      local_cache_layout_.draft_coordinates = registration_context.coordinates;
    }
    local_cache_layout_.fingerprint.append("|spec:");
    local_cache_layout_.fingerprint.append(registration_context.fingerprint);
  }
  local_cache_layout_.tensors.reserve(local_cache_layout_.tensors.size() +
                                      tensor_manifests.size());
  local_cache_layout_.tensors.insert(local_cache_layout_.tensors.end(),
                                     tensor_manifests.begin(),
                                     tensor_manifests.end());
  local_cache_layout_.layout_generation = ++layout_generation_;
  const Status status =
      mooncake_te_->set_local_cache_layout(local_cache_layout_);
  CHECK(status.ok()) << "Failed to publish cache layout: " << status.message();
}

void MooncakeKVCacheTransferDefault::register_kv_cache_spec(
    std::vector<xllm::KVCache>& kv_caches,
    const KVCacheShape& kv_cache_shape,
    torch::ScalarType dtype) {
  CHECK(main_layout_.registered)
      << "Main KV cache must be registered before spec draft KV cache.";
  register_kv_cache(kv_caches, kv_cache_shape, dtype);
}

void MooncakeKVCacheTransferDefault::register_prefill_layerwise_slots(
    const std::vector<xllm::KVCache>& slot_caches,
    const KVCacheShape& kv_cache_shape) {
  CHECK(main_layout_.registered)
      << "Main KV cache must be registered before prefill layerwise slots.";
  CHECK(!spec_layout_.registered)
      << "Prefill layerwise slots must be registered before spec draft cache.";
  if (main_slot_role_buf_ids_.size() < slot_caches.size()) {
    main_slot_role_buf_ids_.resize(slot_caches.size());
  }
  const int64_t ssm_checkpoint_stride =
      kv_cache_shape.linear_ssm_checkpoint_stride();
  const int64_t replicated_block_pages =
      kv_cache_shape.replicated_block_pages();
  const bool npu = Platform::is_npu() && device_.is_privateuseone();

  std::vector<void*> addrs;
  std::vector<size_t> lens;
  std::vector<uint64_t> buf_bytes;
  std::unordered_map<void*, torch::Tensor> host_caches;

  for (size_t slot_id = 0; slot_id < slot_caches.size(); ++slot_id) {
    auto& role_table = main_slot_role_buf_ids_[slot_id];
    for (const KVCacheTensor& cache_tensor :
         get_mooncake_tensors(slot_caches[slot_id])) {
      const torch::Tensor& tensor = cache_tensor.tensor;
      if (!tensor.defined() || tensor.numel() == 0) {
        continue;
      }
      const int32_t role_val = static_cast<int32_t>(
          static_cast<KVCacheTensorRole::Value>(cache_tensor.role));
      CHECK_GE(role_val, 0);
      if (static_cast<size_t>(role_val) >= role_table.size()) {
        role_table.resize(static_cast<size_t>(role_val) + 1, -1);
      }
      const auto existing =
          main_registered_ptr_to_buf_id_.find(tensor.data_ptr());
      if (existing != main_registered_ptr_to_buf_id_.end()) {
        role_table[static_cast<size_t>(role_val)] = existing->second;
        continue;
      }
      const int64_t buffer_id =
          main_layout_.offset + main_layout_.total_buf_cnt++;
      if (npu && tensor.device().is_cpu()) {
        host_caches.emplace(tensor.data_ptr(), tensor);
      }
      add_buf(tensor,
              addrs,
              lens,
              buf_bytes,
              physical_rows_per_resource(cache_tensor.role,
                                         replicated_block_pages,
                                         ssm_checkpoint_stride));
      main_registered_ptr_to_buf_id_.emplace(tensor.data_ptr(), buffer_id);
      role_table[static_cast<size_t>(role_val)] = buffer_id;
      if (buffer_id >= static_cast<int64_t>(main_buf_id_to_role_.size())) {
        main_buf_id_to_role_.resize(static_cast<size_t>(buffer_id) + 1, -1);
      }
      main_buf_id_to_role_[static_cast<size_t>(buffer_id)] = role_val;
    }
  }

  if (!addrs.empty()) {
    if (!mooncake_te_->register_memory(std::move(addrs),
                                       std::move(lens),
                                       buf_bytes,
                                       std::move(host_caches))) {
      LOG(FATAL) << "register_prefill_layerwise_slots failed";
    }
    LOG(INFO) << "register_prefill_layerwise_slots registered "
              << buf_bytes.size() << " extra physical slot buffer(s).";
  }
}

bool MooncakeKVCacheTransferDefault::remap_layer_slot_regions(
    int64_t layer_index,
    const std::vector<int32_t>& layer_slots,
    std::vector<ByteRegion>* regions) const {
  CHECK(regions != nullptr);
  if (layer_slots.size() != static_cast<size_t>(main_layout_.num_layers) ||
      layer_index < 0 || layer_index >= main_layout_.num_layers) {
    LOG(ERROR) << "Invalid layer_slots size=" << layer_slots.size()
               << ", expected=" << main_layout_.num_layers
               << ", layer=" << layer_index;
    return false;
  }
  const int32_t target_slot = layer_slots[static_cast<size_t>(layer_index)];
  if (target_slot < 0 ||
      static_cast<size_t>(target_slot) >= main_slot_role_buf_ids_.size()) {
    LOG(ERROR) << "Target physical slot out of range: slot=" << target_slot
               << ", slot_count=" << main_slot_role_buf_ids_.size()
               << ", layer=" << layer_index;
    return false;
  }
  if (static_cast<size_t>(layer_index) < main_layer_static_slot_.size() &&
      target_slot ==
          main_layer_static_slot_[static_cast<size_t>(layer_index)]) {
    return true;
  }
  const auto& target_roles =
      main_slot_role_buf_ids_[static_cast<size_t>(target_slot)];
  for (ByteRegion& region : *regions) {
    if (region.local_buffer_id >= main_buf_id_to_role_.size()) {
      LOG(ERROR) << "Unknown local_buffer_id=" << region.local_buffer_id
                 << " during layer slot remap, layer=" << layer_index;
      return false;
    }
    const int32_t role =
        main_buf_id_to_role_[static_cast<size_t>(region.local_buffer_id)];
    if (role < 0 || static_cast<size_t>(role) >= target_roles.size() ||
        target_roles[static_cast<size_t>(role)] < 0) {
      LOG(ERROR) << "Target slot missing registered buffer for role=" << role
                 << ", target_slot=" << target_slot
                 << ", layer=" << layer_index;
      return false;
    }
    region.local_buffer_id =
        static_cast<uint64_t>(target_roles[static_cast<size_t>(role)]);
  }
  return true;
}

void MooncakeKVCacheTransferDefault::add_buf(const torch::Tensor& tensor,
                                             std::vector<void*>& addrs,
                                             std::vector<size_t>& lens,
                                             std::vector<uint64_t>& buf_bytes,
                                             int64_t rows_per_resource) const {
  if (!tensor.defined() || tensor.numel() == 0) {
    return;
  }

  CHECK_GT(tensor.dim(), 0) << "cache tensor dim must be positive";
  CHECK(tensor.is_contiguous())
      << "Mooncake registration requires a contiguous cache tensor";
  const int64_t block_count = tensor.size(0);
  CHECK_GT(block_count, 0) << "cache tensor block dim must be positive";
  CHECK_GT(rows_per_resource, 0);
  CHECK_EQ(block_count % rows_per_resource, 0)
      << "cache tensor rows must be divisible by physical rows per resource";
  const int64_t resource_count = block_count / rows_per_resource;

  const int64_t storage_offset = tensor.storage_offset();
  CHECK_GE(storage_offset, 0) << "tensor storage offset must be non-negative";
  const size_t element_size = tensor.element_size();
  CHECK_GT(element_size, static_cast<size_t>(0))
      << "tensor element byte size must be positive";
  CHECK_LE(static_cast<size_t>(storage_offset),
           std::numeric_limits<size_t>::max() / element_size)
      << "tensor storage offset byte size overflow";
  const size_t storage_offset_bytes =
      static_cast<size_t>(storage_offset) * element_size;
  const size_t storage_bytes = tensor.storage().nbytes();
  CHECK_LE(storage_offset_bytes, storage_bytes)
      << "tensor storage offset exceeds storage capacity";
  const size_t available_bytes = storage_bytes - storage_offset_bytes;

  const size_t logical_bytes = static_cast<size_t>(tensor.nbytes());
  CHECK_EQ(logical_bytes % static_cast<size_t>(resource_count),
           static_cast<size_t>(0))
      << "cache tensor bytes must be divisible by resource count";
  const size_t block_bytes =
      logical_bytes / static_cast<size_t>(resource_count);
  CHECK_GT(block_bytes, static_cast<size_t>(0))
      << "cache tensor block byte size must be positive";

  CHECK_GE(available_bytes, logical_bytes)
      << "Mooncake registration exceeds tensor storage capacity: "
      << "logical_bytes=" << logical_bytes
      << ", available_bytes=" << available_bytes
      << ", block_bytes=" << block_bytes;

  addrs.emplace_back(tensor.data_ptr());
  lens.emplace_back(logical_bytes);
  buf_bytes.emplace_back(static_cast<uint64_t>(block_bytes));
}

bool MooncakeKVCacheTransferDefault::append_buffer_mappings(
    const BufLayout& layout,
    const std::vector<int64_t>& layer_ids,
    const std::vector<KVTransferMapping>& mappings,
    std::vector<MooncakeTransferEngine::BufferTransferMapping>* buffer_mappings)
    const {
  CHECK(buffer_mappings != nullptr);
  CHECK(layout.registered) << "KV cache is not registered.";
  CHECK_EQ(layout.layers.size(), static_cast<size_t>(layout.num_layers));

  std::unordered_map<int32_t, const KVTransferMapping*> mappings_by_group;
  mappings_by_group.reserve(mappings.size());
  for (const KVTransferMapping& mapping : mappings) {
    if (mapping.local_ids.size() != mapping.remote_ids.size()) {
      LOG(ERROR) << "KV cache mapping size mismatch, group_id="
                 << mapping.group_id << ", local=" << mapping.local_ids.size()
                 << ", remote=" << mapping.remote_ids.size();
      return false;
    }
    if (!mappings_by_group.emplace(mapping.group_id, &mapping).second) {
      LOG(ERROR) << "Duplicate KV cache transfer mapping, group_id="
                 << mapping.group_id;
      return false;
    }
  }

  std::vector<int64_t> active_layer_ids;
  if (layer_ids.empty()) {
    active_layer_ids.resize(static_cast<size_t>(layout.num_layers));
    std::iota(active_layer_ids.begin(), active_layer_ids.end(), 0);
  } else {
    active_layer_ids = layer_ids;
  }

  for (int64_t layer_id : active_layer_ids) {
    CHECK_GE(layer_id, 0) << "layer_id must be non-negative";
    CHECK_LT(layer_id, layout.num_layers) << "layer_id out of range";
  }

  for (int64_t layer_id : active_layer_ids) {
    const std::vector<RegisteredBufferDesc>& layer_buffers =
        layout.layers[static_cast<size_t>(layer_id)];
    for (const RegisteredBufferDesc& buffer : layer_buffers) {
      const auto mapping_it = mappings_by_group.find(buffer.group_id);
      if (mapping_it == mappings_by_group.end()) {
        LOG(ERROR) << "Missing KV cache transfer mapping, layer=" << layer_id
                   << ", buf_id=" << buffer.buf_id
                   << ", role=" << buffer.role.to_string()
                   << ", group_id=" << buffer.group_id;
        return false;
      }
      const KVTransferMapping& mapping = *mapping_it->second;
      if (mapping.local_ids.empty()) {
        continue;
      }
      MooncakeTransferEngine::BufferTransferMapping buffer_mapping;
      buffer_mapping.buf_id = buffer.buf_id;
      buffer_mapping.local_ids = mapping.local_ids;
      buffer_mapping.remote_ids = mapping.remote_ids;
      buffer_mappings->emplace_back(std::move(buffer_mapping));
    }
  }
  return true;
}

void MooncakeKVCacheTransferDefault::register_kv_cache_impl(
    const std::vector<xllm::KVCache>& kv_caches,
    int64_t ssm_checkpoint_stride,
    int64_t replicated_block_pages,
    bool has_grouped_cache_layout) {
  std::vector<void*> addrs;
  std::vector<size_t> lens;
  std::vector<uint64_t> buf_bytes;
  addrs.reserve(kv_caches.size() * 4);
  lens.reserve(kv_caches.size() * 4);
  buf_bytes.reserve(kv_caches.size() * 4);
  std::unordered_set<void*> physical_buffers;
  std::unordered_map<void*, torch::Tensor> host_caches;
  const bool npu = Platform::is_npu() && device_.is_privateuseone();

  for (const KVCache& cache : kv_caches) {
    const std::vector<KVCacheTensor> transfer_tensors =
        get_mooncake_tensors(cache);
    for (const KVCacheTensor& cache_tensor : transfer_tensors) {
      if (!physical_buffers.emplace(cache_tensor.tensor.data_ptr()).second) {
        continue;
      }
      if (npu && cache_tensor.tensor.device().is_cpu()) {
        host_caches.emplace(cache_tensor.tensor.data_ptr(),
                            cache_tensor.tensor);
      }
      add_buf(cache_tensor.tensor,
              addrs,
              lens,
              buf_bytes,
              uses_grouped_local_index_page(cache_tensor.role,
                                            has_grouped_cache_layout)
                  ? 1
                  : physical_rows_per_resource(cache_tensor.role,
                                               replicated_block_pages,
                                               ssm_checkpoint_stride));
    }
  }

  if (!mooncake_te_->register_memory(std::move(addrs),
                                     std::move(lens),
                                     buf_bytes,
                                     std::move(host_caches))) {
    LOG(FATAL) << "register_kv_cache_impl failed";
  }

  LOG(INFO) << "register_kv_cache_impl success, registered_layers="
            << kv_caches.size() << ", buffers=" << buf_bytes.size();
}

bool MooncakeKVCacheTransferDefault::prepare_draft_transfer_infos(
    std::vector<TransferKVInfo>& transfer_kv_infos) const {
  if (!spec_layout_.registered || spec_layout_.group_ids.empty()) {
    LOG(ERROR) << "Draft KV cache groups are not registered.";
    return false;
  }
  for (TransferKVInfo& info : transfer_kv_infos) {
    for (const int32_t group_id : spec_layout_.group_ids) {
      const bool has_mapping =
          std::any_of(info.mappings.begin(),
                      info.mappings.end(),
                      [group_id](const KVTransferMapping& mapping) {
                        return mapping.group_id == group_id;
                      });
      if (!has_mapping) {
        LOG(ERROR) << "Missing draft KV cache transfer mapping, request_id="
                   << info.request_id << ", group_id=" << group_id;
        return false;
      }
    }
    std::vector<KVTransferMapping> retained;
    retained.reserve(info.mappings.size());
    for (KVTransferMapping& mapping : info.mappings) {
      if (!spec_layout_.group_ids.contains(mapping.group_id)) {
        continue;
      }
      retained.emplace_back(std::move(mapping));
    }
    info.mappings = std::move(retained);
  }
  return true;
}

bool MooncakeKVCacheTransferDefault::pull_kv_blocks(
    const uint64_t src_cluster_id,
    const std::string& src_addr,
    const std::vector<KVTransferMapping>& mappings,
    const std::string& rpc_attempt_id) {
  MooncakeTransferEngine::MoveObservation observation;
  observation.failure_stage = "mapping";
  bool success = false;
  auto report = folly::makeGuard([&] {
    observe_transfer_span(observation, "PULL");
    if (!success || VLOG_IS_ON(3)) {
      log_transfer(observation,
                   "PULL",
                   src_addr,
                   "rpc_attempt_id",
                   encode_log_field(rpc_attempt_id),
                   success);
    }
  });
  std::vector<int64_t> layer_ids;
  std::vector<MooncakeTransferEngine::BufferTransferMapping> buffer_mappings;
  if (!append_buffer_mappings(
          main_layout_, layer_ids, mappings, &buffer_mappings)) {
    return false;
  }
  if (spec_layout_.registered &&
      !append_buffer_mappings(
          spec_layout_, layer_ids, mappings, &buffer_mappings)) {
    return false;
  }
  success =
      mooncake_te_->move_memory_groups(src_addr,
                                       buffer_mappings,
                                       MooncakeTransferEngine::MoveOpcode::READ,
                                       &observation);
  if (!success) {
    LOG(ERROR) << "Pull KV cache mappings failed.";
    return false;
  }
  VLOG(1) << "[Mooncake][PDTransfer] direction=pull, cluster_id="
          << src_cluster_id << ", remote=" << src_addr
          << ", mapping_groups=" << mappings.size()
          << ", buffers=" << buffer_mappings.size() << ", success=true";
  return true;
}

void MooncakeKVCacheTransferBase::merge_kv_blocks(
    std::unordered_map<std::string, KVCacheInfo>& merged_kv_infos,
    const std::vector<TransferKVInfo>& transfer_kv_infos,
    const ParallelArgs& parallel_args) {
  (void)parallel_args;
  std::unordered_map<std::string, std::unordered_set<std::string>>
      seen_request_ids;
  for (const TransferKVInfo& info : transfer_kv_infos) {
    const int32_t dst_dp_size = info.remote_instance_info.dp_size;
    const int32_t dst_world_size =
        static_cast<int32_t>(info.remote_instance_info.cluster_ids.size());
    if (dst_dp_size <= 0 || dst_world_size <= 0 ||
        dst_world_size % dst_dp_size != 0 || info.dp_rank < 0 ||
        info.dp_rank >= dst_dp_size ||
        info.remote_instance_info.addrs.size() !=
            info.remote_instance_info.cluster_ids.size()) {
      LOG(ERROR) << "event=pd_kv_transfer mode=PUSH result=failed"
                 << " completed_bytes=0 failure_stage=topology request_ids="
                 << encode_log_field(info.request_id) << " reservation_ids="
                 << encode_log_field(info.reservation_id);
      continue;
    }
    const int32_t dst_tp_size = dst_world_size / dst_dp_size;
    const int32_t begin = info.dp_rank * dst_tp_size;
    const int32_t end = begin + dst_tp_size;
    for (int32_t dst_rank = begin; dst_rank < end; ++dst_rank) {
      merge_kv_info(merged_kv_infos, seen_request_ids, info, dst_rank);
    }
  }
}

std::vector<KVTransferTaskResult>
MooncakeKVCacheTransferDefault::push_kv_blocks(
    std::unordered_map<std::string, KVCacheInfo>& merged_kv_infos,
    std::shared_ptr<KVPushSynchronizerImpl>& layer_synchronizer,
    bool is_spec_draft,
    int32_t kv_split_rank,
    int32_t kv_split_size,
    const PushCompletionCallback& completion_callback,
    const std::vector<int32_t>& layer_slots) {
  const BufLayout& layout = is_spec_draft ? spec_layout_ : main_layout_;
  CHECK(layout.registered) << "KV cache is not registered.";
  const int64_t num_layers = layout.num_layers;

  std::vector<std::string> keys;
  keys.reserve(merged_kv_infos.size());
  for (const auto& pair : merged_kv_infos) {
    keys.push_back(pair.first);
  }
  if (kv_split_size > 1) {
    keys = rotate_dst_rank(keys, kv_split_rank);
  }

  std::unordered_set<std::string> failed_keys;
  std::unordered_set<std::string> unsafe_keys;
  const CacheNamespace cache_namespace =
      is_spec_draft ? CacheNamespace::SPEC_DRAFT : CacheNamespace::MAIN;
  const bool has_completion_callback =
      !is_spec_draft && (static_cast<bool>(completion_callback) ||
                         has_push_completion_callback());

  // Skip explicit PLAN_ONLY peers upfront so the per-layer loop and observation
  // reporting never acquire the core lock, allocate no-op map entries, or bind
  // no-op peers. Unnegotiated peers remain in active_keys so
  // bind_outgoing_regions() preserves their error contract.
  std::vector<std::string> active_keys;
  active_keys.reserve(keys.size());
  for (const std::string& key : keys) {
    const KVCacheInfo& kv_info = merged_kv_infos.at(key);
    if (!mooncake_te_->is_plan_only_peer(kv_info.dst_addr)) {
      active_keys.push_back(key);
    }
  }

  std::unordered_map<std::string, MooncakeTransferEngine::MoveObservation>
      observations;
  observations.reserve(active_keys.size());
  for (const auto& key : active_keys) {
    auto& observation = observations[key];
    const auto& queued = merged_kv_infos.at(key).queued_at;
    if (queued) {
      observation.started = *queued;
    }
  }

  // When no per-layer completion callback fences rotating prefill slots, trim
  // trailing layers with no outgoing KV regions (e.g. L21..L39 on V4.1) so
  // transfer retirement finishes immediately after the last KV-owning layer.
  bool all_peers_negotiated = true;
  int64_t effective_num_layers = num_layers;
  if (!has_completion_callback) {
    if (active_keys.empty()) {
      effective_num_layers = 0;
    } else {
      int64_t max_active_layer = -1;
      for (const std::string& key : active_keys) {
        const auto peer_max = mooncake_te_->max_outgoing_layer(
            merged_kv_infos.at(key).dst_addr, cache_namespace);
        if (!peer_max.has_value()) {
          all_peers_negotiated = false;
          break;
        }
        max_active_layer = std::max(max_active_layer, *peer_max);
      }
      if (all_peers_negotiated) {
        effective_num_layers =
            (max_active_layer < 0)
                ? 0
                : std::min(num_layers, max_active_layer + 1);
      }
    }
  }

  // Pipeline RDMA batch submissions across back-to-back layers. Spec-draft
  // context-KV layers complete in rapid succession on GPU so pipelining cuts
  // critical-path draft push latency in half; target layers are separated by
  // multi-ms GPU compute and retire immediately unless explicitly overridden
  // via XLLM_PD_MAX_INFLIGHT_BATCHES > 1 so Mooncake BatchIDs and RDMA latency
  // metrics are not held open across GPU layer gaps.
  static const int64_t kEnvMaxInflightBatches = []() -> int64_t {
    const char* env_val = std::getenv("XLLM_PD_MAX_INFLIGHT_BATCHES");
    if (env_val != nullptr && env_val[0] != '\0') {
      const long parsed = std::strtol(env_val, nullptr, 10);
      if (parsed >= 1 && parsed <= 128) {
        return static_cast<int64_t>(parsed);
      }
    }
    return -1;
  }();
  const size_t max_inflight_batches =
      kEnvMaxInflightBatches > 0
          ? static_cast<size_t>(kEnvMaxInflightBatches)
          : (is_spec_draft ? 16u : 1u);
  const bool use_pipeline = max_inflight_batches > 1 &&
                            !has_completion_callback && layer_slots.empty() &&
                            mooncake_te_->supports_pipelined_region_move();

  struct InflightBatch {
    std::string key;
    MooncakeTransferEngine::PendingRegionBatch batch;
  };
  std::deque<InflightBatch> inflight;
  auto record_batch_failure = [&](const std::string& key, bool unsafe) {
    failed_keys.insert(key);
    if (unsafe) {
      unsafe_keys.insert(key);
    }
  };
  auto retire_front_blocking = [&]() {
    InflightBatch item = std::move(inflight.front());
    inflight.pop_front();
    bool unsafe = false;
    if (!mooncake_te_->retire_pending_batch(item.batch, &unsafe)) {
      LOG(ERROR) << "Push KV byte regions failed (pipelined retire), "
                 << "destination=" << item.batch.remote_addr
                 << ", unsafe=" << unsafe;
      record_batch_failure(item.key, unsafe);
    }
  };
  auto drain_completed_nonblocking = [&]() {
    while (!inflight.empty()) {
      bool succeeded = true;
      bool unsafe = false;
      if (!mooncake_te_->try_retire_pending_batch(
              inflight.front().batch, &succeeded, &unsafe)) {
        break;
      }
      const std::string key = std::move(inflight.front().key);
      const std::string dst_addr = inflight.front().batch.remote_addr;
      inflight.pop_front();
      if (!succeeded) {
        LOG(ERROR) << "Push KV byte regions failed (pipelined poll), "
                   << "destination=" << dst_addr << ", unsafe=" << unsafe;
        record_batch_failure(key, unsafe);
      }
    }
  };
  // Always drain in-flight DMA before returning or unwinding so source KV
  // blocks are never released while RDMA is still reading them.
  auto inflight_guard = folly::makeGuard([&]() {
    while (!inflight.empty()) {
      retire_front_blocking();
    }
  });

  for (int64_t layer_index = 0; layer_index < effective_num_layers;
       ++layer_index) {
    if (!has_completion_callback && all_peers_negotiated) {
      bool any_peer_has_layer = false;
      for (const std::string& key : active_keys) {
        if (failed_keys.find(key) != failed_keys.end()) {
          continue;
        }
        if (mooncake_te_->has_outgoing_layer(merged_kv_infos.at(key).dst_addr,
                                             cache_namespace,
                                             layer_index)) {
          any_peer_has_layer = true;
          break;
        }
      }
      if (!any_peer_has_layer) {
        if (use_pipeline) {
          drain_completed_nonblocking();
        }
        continue;
      }
    }
    if (!layer_synchronizer->synchronize_layer(layer_index)) {
      LOG(ERROR) << "Synchronize KV cache layer failed, layer=" << layer_index;
      for (const std::string& key : active_keys) {
        if (failed_keys.insert(key).second) {
          observations.at(key).failure_stage = "layer_sync";
        }
      }
      if (!is_spec_draft) {
        notify_push_completion(layer_index, false, completion_callback);
      }
      if (!has_completion_callback) {
        break;
      }
      continue;
    }
    bool layer_safe = true;
    for (const std::string& key : active_keys) {
      if (failed_keys.find(key) != failed_keys.end()) {
        continue;
      }
      const KVCacheInfo& kv_info = merged_kv_infos.at(key);
      if (all_peers_negotiated &&
          !mooncake_te_->has_outgoing_layer(
              kv_info.dst_addr, cache_namespace, layer_index)) {
        continue;
      }
      std::vector<ByteRegion> regions;
      const Status bind_status =
          mooncake_te_->bind_outgoing_regions(kv_info.dst_addr,
                                              kv_info.mappings,
                                              cache_namespace,
                                              layer_index,
                                              &regions);
      if (!bind_status.ok()) {
        LOG(ERROR) << "Bind KV byte regions failed, layer=" << layer_index
                   << ", destination=" << kv_info.dst_addr << ": "
                   << bind_status.message();
        observations.at(key).failure_stage = "bind";
        failed_keys.insert(key);
        continue;
      }
      if (regions.empty()) {
        continue;
      }
      if (!is_spec_draft && !layer_slots.empty() &&
          !remap_layer_slot_regions(layer_index, layer_slots, &regions)) {
        LOG(ERROR) << "Remap KV byte regions failed, layer=" << layer_index
                   << ", destination=" << kv_info.dst_addr;
        observations.at(key).failure_stage = "slot_remap";
        failed_keys.insert(key);
        continue;
      }
      if (use_pipeline) {
        drain_completed_nonblocking();
        while (inflight.size() >= max_inflight_batches) {
          retire_front_blocking();
        }
        if (failed_keys.find(key) != failed_keys.end()) {
          continue;
        }
        std::vector<MooncakeTransferEngine::PendingRegionBatch> submitted;
        bool unsafe = false;
        const bool ok = mooncake_te_->submit_memory_regions_async(
            kv_info.dst_addr,
            regions,
            MooncakeTransferEngine::MoveOpcode::WRITE,
            &submitted,
            &unsafe,
            &observations.at(key));
        for (auto& batch : submitted) {
          inflight.push_back(InflightBatch{key, std::move(batch)});
        }
        if (!ok) {
          LOG(ERROR) << "Push KV byte regions failed (pipelined submit), "
                     << "layer=" << layer_index
                     << ", destination=" << kv_info.dst_addr
                     << ", unsafe=" << unsafe;
          record_batch_failure(key, unsafe);
        }
      } else {
        bool unsafe = false;
        const bool success = mooncake_te_->move_memory_regions(
            kv_info.dst_addr,
            regions,
            MooncakeTransferEngine::MoveOpcode::WRITE,
            &unsafe,
            &observations.at(key));
        if (!success) {
          LOG(ERROR) << "Push KV byte regions failed, layer=" << layer_index
                     << ", destination=" << kv_info.dst_addr
                     << ", unsafe=" << unsafe;
          failed_keys.insert(key);
          if (unsafe) {
            unsafe_keys.insert(key);
            layer_safe = false;
          }
        }
      }
    }
    if (!is_spec_draft) {
      notify_push_completion(layer_index, layer_safe, completion_callback);
    }
  }
  while (!inflight.empty()) {
    retire_front_blocking();
  }
  inflight_guard.dismiss();
  std::vector<KVTransferTaskResult> results;
  results.reserve(failed_keys.size());
  for (const std::string& key : active_keys) {
    const bool success = failed_keys.find(key) == failed_keys.end();
    observe_transfer_span(observations.at(key), "PUSH");
    if (!success || VLOG_IS_ON(3)) {
      const auto& info = merged_kv_infos.at(key);
      log_transfer(observations.at(key),
                   "PUSH",
                   info.dst_addr,
                   "request_ids",
                   join_log_ids(info.request_ids),
                   success,
                   is_spec_draft,
                   join_log_ids(info.reservation_ids));
    }
    if (success) {
      continue;
    }
    results.push_back({merged_kv_infos.at(key).request_ids,
                       unsafe_keys.find(key) == unsafe_keys.end()
                           ? KVTransferErrorCode::FAILED
                           : KVTransferErrorCode::UNSAFE});
  }
  VLOG(10) << "[Mooncake][PDTransfer] direction=push, destinations="
           << keys.size() << ", layers=" << num_layers
           << ", failed_tasks=" << results.size();
  return results;
}

// ============================================================================
}  // namespace xllm
