/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "framework/kv_cache/prefill_layerwise_kv_cache.h"

#include <fcntl.h>
#include <folly/ScopeGuard.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <new>
#include <sstream>
#include <utility>

#include "core/common/constants.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "framework/kv_cache_transfer/host_transfer/transfer.h"
#include "framework/model/model_input_params.h"
#include "framework/parallel_state/process_group.h"
#include "platform/device.h"
#include "util/threadpool.h"
#if defined(USE_NPU)
#include <c10/core/DeviceGuard.h>

#include "platform/npu/npu_host_registration.h"
#endif

namespace xllm {
namespace {

constexpr int32_t kCopyStreamTimeoutMs = 60000;
constexpr int32_t kCohortSlots = 4;
constexpr size_t kSkippedRingSize = 64;
constexpr size_t kSaveWorker = 0;
constexpr size_t kDirectRestoreWorker = 0;

template <typename Copy>
std::shared_future<bool> schedule_copy(ThreadPool& workers,
                                       size_t worker,
                                       Copy copy) {
  std::promise<bool> completion;
  std::shared_future<bool> ready = completion.get_future();
  workers.schedule_with_tid(
      [copy = std::move(copy), completion = std::move(completion)]() mutable {
        torch::InferenceMode inference_guard;
        completion.set_value(copy());
      },
      worker);
  return ready;
}

bool wait_for_copy(const std::shared_future<bool>& ready,
                   int64_t layer_index,
                   const char* direction) {
  if (!ready.valid()) {
    return true;
  }
  CHECK(ready.wait_for(std::chrono::milliseconds(kCopyStreamTimeoutMs)) ==
        std::future_status::ready)
      << "Prefill KV copy timed out: layer=" << layer_index
      << ", direction=" << direction;
  return ready.get();
}

template <typename Fn>
void run_on_stream(const Stream* stream, Fn&& fn) {
  c10::OptionalStreamGuard stream_guard;
  if (stream != nullptr) {
    stream_guard.reset_stream(stream->get_stream()->unwrap());
  }
  std::forward<Fn>(fn)();
}

int64_t page_aligned_bytes(int64_t bytes) {
  const int64_t page = host_page_size();
  CHECK_LE(bytes, std::numeric_limits<int64_t>::max() - (page - 1));
  return ((bytes + page - 1) / page) * page;
}

int64_t align8(int64_t offset) { return (offset + 7) & ~int64_t{7}; }

torch::Tensor gather_host_metadata(ProcessGroup& group,
                                   const torch::Tensor& metadata) {
  const torch::Tensor result =
      group.allgather_base_sync(metadata.to(group.device()))
          .to(torch::kCPU)
          .contiguous();
  CHECK_EQ(result.dim(), 2);
  CHECK_EQ(result.size(0), group.world_size());
  CHECK_EQ(result.size(1), metadata.numel());
  return result;
}

class HostBatchLock final {
 public:
  explicit HostBatchLock(pthread_mutex_t& mutex) : mutex_(mutex) {
    CHECK_EQ(pthread_mutex_lock(&mutex_), 0)
        << "Prefill Host KV lock lost its owner";
  }

  ~HostBatchLock() { CHECK_EQ(pthread_mutex_unlock(&mutex_), 0); }

  template <typename Ready>
  bool wait(pthread_cond_t& condition, Ready ready) {
    timespec deadline{};
    PCHECK(clock_gettime(CLOCK_MONOTONIC, &deadline) == 0);
    deadline.tv_sec += kCopyStreamTimeoutMs / 1000;
    while (!ready()) {
      const int32_t error =
          pthread_cond_timedwait(&condition, &mutex_, &deadline);
      if (error == ETIMEDOUT) {
        return ready();
      }
      CHECK_EQ(error, 0) << "Prefill Host KV wait lost the shared lock";
    }
    return true;
  }

 private:
  pthread_mutex_t& mutex_;
};

torch::Tensor allocate_device_tensor(const std::vector<int64_t>& shape,
                                     torch::ScalarType dtype,
                                     const torch::Device& device,
                                     const KVCacheCreateOptions& options,
                                     bool force_nd = false) {
  if (device.is_cpu()) {
    return torch::zeros(shape, torch::dtype(dtype).device(device));
  }
#if defined(USE_NPU)
  const aclFormat format =
      force_nd ? ACL_FORMAT_ND : get_npu_kv_cache_format(options.model_type());
  // Keep the same allocator selection as the regular KV cache path; the
  // layerwise device slots do not require huge pages for the batched D2H/H2D
  // copies (the Host side is page-aligned separately).
  if (options.enable_kv_cache_huge_page_allocator()) {
    return alloc_npu_huge_page_tensor(shape, dtype, format);
  }
  return at_npu::native::npu_format_cast(
      torch::empty(shape, torch::dtype(dtype).device(device)), format);
#else
  LOG(FATAL) << "Prefill layerwise KV offload requires NPU.";
  return {};
#endif
}

torch::ScalarType kpool_tail_scalar_type() {
#if defined(USE_NPU)
  return torch::kFloat32;
#else
  return torch::kBFloat16;
#endif
}

torch::Tensor allocate_host_tensor(const torch::Tensor& device_tensor,
                                   int64_t* host_bytes) {
  if (!device_tensor.defined()) {
    return {};
  }
  if (device_tensor.device().is_cpu()) {
    *host_bytes += static_cast<int64_t>(device_tensor.nbytes());
    return torch::zeros_like(device_tensor);
  }
  auto region = std::make_shared<HostPageAlignedRegion>();
  torch::Tensor tensor;
  create_host_page_aligned_tensor(device_tensor.sizes().vec(),
                                  device_tensor.scalar_type(),
                                  &tensor,
                                  region.get());
  *host_bytes += static_cast<int64_t>(region->total_bytes);
  // Transfer registration is destroyed before the cache owner. Tensor views
  // retain this allocation too, including tensors held by the model executor.
  return torch::from_blob(
      region->base_ptr,
      tensor.sizes(),
      [region](void* /*unused*/) {},
      tensor.options());
}

KVCache make_cache(const KVCacheTensors& kv,
                   const torch::Tensor& index,
                   const std::optional<torch::Tensor>& scale,
                   const torch::Tensor& kpool_tail) {
  if (!index.defined()) {
    return KVCache(kv);
  }
  IndexedKVCacheTensors tensors;
  tensors.kv_cache_tensors = kv;
  tensors.index_cache = index;
  tensors.index_cache_scale = scale;
  tensors.kpool_tail = kpool_tail;
  return KVCache(tensors);
}

KVCache make_linear_cache(const torch::Tensor& conv, const torch::Tensor& ssm) {
  LinearAttentionKVCacheTensors tensors;
  tensors.conv_cache = conv;
  tensors.ssm_cache = ssm;
  return KVCache(tensors);
}

void normalize_blocks(std::vector<int64_t>* blocks) {
  std::sort(blocks->begin(), blocks->end());
  blocks->erase(std::unique(blocks->begin(), blocks->end()), blocks->end());
}

bool blocks_intersect(const std::vector<int64_t>& lhs,
                      const std::vector<int64_t>& rhs) {
  auto it_l = lhs.begin();
  auto it_r = rhs.begin();
  while (it_l != lhs.end() && it_r != rhs.end()) {
    if (*it_l == *it_r) {
      return true;
    }
    if (*it_l < *it_r) {
      ++it_l;
    } else {
      ++it_r;
    }
  }
  return false;
}

bool match_direct_blocks(const HostKVGroupLayout& group,
                         const std::vector<HostKVMapping>& mappings,
                         const std::vector<int64_t>& blocks,
                         std::vector<std::pair<int64_t, int64_t>>& sources) {
  sources.reserve(blocks.size());
  const int64_t capacity = group.host_roles.begin()->second.size(0);
  for (const HostKVMapping& mapping : mappings) {
    if (mapping.group_id != group.group_id ||
        !std::binary_search(
            blocks.begin(), blocks.end(), mapping.device_block_id)) {
      continue;
    }
    if (mapping.host_block_id < 0 || mapping.host_block_id >= capacity) {
      return false;
    }
    sources.emplace_back(mapping.device_block_id, mapping.host_block_id);
  }
  std::sort(sources.begin(), sources.end());
  return std::equal(
      blocks.begin(),
      blocks.end(),
      sources.begin(),
      sources.end(),
      [](int64_t block, const auto& source) { return block == source.first; });
}

void advance_past_skipped(uint64_t& watermark, const uint64_t* skipped_ring) {
  while (skipped_ring[(watermark + 1) % kSkippedRingSize] == watermark + 1) {
    ++watermark;
  }
}

}  // namespace

struct PrefillLayerwiseForwardContext::InitialHostLoadPlan {
  struct DirectLayer {
    int64_t slot = -1;
    size_t group_index = 0;
  };

  // Retain the canonical Host tensors and the storage behind the group views.
  std::shared_ptr<const HostKVLayout> layout;
  std::vector<DirectLayer> direct_layers;
  std::vector<std::vector<std::pair<int64_t, int64_t>>> block_sources;
  std::vector<int64_t> direct_blocks;
  std::vector<int64_t> buffer_pool_blocks;
  uint64_t buffer_pool_dependency = 0;
};

struct PrefillLayerwiseHostPool::CohortSlot {
  uint64_t seq = 0;
  uint64_t batch_id = 0;
  uint64_t accepted_seq = 0;
  int64_t read_size = 0;
  int64_t write_size = 0;
  int64_t read_linear_size = 0;
  int64_t write_linear_size = 0;
  int32_t arrivals = 0;
  int32_t departures = 0;
  bool in_use = false;
  bool rejected = false;
};

struct PrefillLayerwiseHostPool::BatchState {
  pthread_mutex_t mutex;
  pthread_cond_t condition;
  uint64_t next_accepted_seq = 0;
  uint64_t registered_restore = 0;
  uint64_t completed_restore = 0;
  uint64_t layer_restore = 0;
  int64_t restored_layers = 0;
  bool failed = false;
  CohortSlot cohorts[kCohortSlots];
};

namespace {

struct SharedControlLayout {
  int64_t cohort_blocks_offset = 0;
  int64_t read_done_offset = 0;
  int64_t write_done_offset = 0;
  int64_t read_skipped_offset = 0;
  int64_t write_skipped_offset = 0;
  int64_t restore_blocks_offset = 0;
  int64_t total_control_bytes = 0;
};

SharedControlLayout compute_shared_control_layout(int32_t rank_count,
                                                  int64_t layers,
                                                  int64_t blocks,
                                                  int64_t linear_slots,
                                                  int64_t batch_state_size,
                                                  bool enable_host_restore) {
  SharedControlLayout layout;
  layout.cohort_blocks_offset = align8(batch_state_size);
  const int64_t cohort_stride = 2 * blocks + 2 * linear_slots;
  const int64_t cohort_blocks_bytes = static_cast<int64_t>(kCohortSlots) *
                                      cohort_stride *
                                      static_cast<int64_t>(sizeof(int64_t));
  layout.read_done_offset = layout.cohort_blocks_offset + cohort_blocks_bytes;
  const int64_t read_done_bytes = layers * static_cast<int64_t>(rank_count) *
                                  static_cast<int64_t>(sizeof(uint64_t));
  layout.write_done_offset = layout.read_done_offset + read_done_bytes;
  const int64_t write_done_bytes =
      layers * static_cast<int64_t>(sizeof(uint64_t));
  layout.read_skipped_offset = layout.write_done_offset + write_done_bytes;
  const int64_t read_skipped_bytes = static_cast<int64_t>(rank_count) *
                                     static_cast<int64_t>(kSkippedRingSize) *
                                     static_cast<int64_t>(sizeof(uint64_t));
  layout.write_skipped_offset = layout.read_skipped_offset + read_skipped_bytes;
  const int64_t write_skipped_bytes = static_cast<int64_t>(kSkippedRingSize) *
                                      static_cast<int64_t>(sizeof(uint64_t));
  layout.restore_blocks_offset =
      layout.write_skipped_offset + write_skipped_bytes;
  const int64_t restore_blocks_bytes =
      enable_host_restore ? blocks * static_cast<int64_t>(sizeof(uint64_t)) : 0;
  layout.total_control_bytes =
      page_aligned_bytes(layout.restore_blocks_offset + restore_blocks_bytes);
  return layout;
}

}  // namespace

class PrefillLayerwiseHostPool::Mapping final {
 public:
  Mapping(int32_t descriptor, int64_t bytes, const torch::Device& device)
      : descriptor_(descriptor), bytes_(bytes), device_(device) {
    data_ = mmap(
        nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, descriptor_, 0);
    PCHECK(data_ != MAP_FAILED) << "Cannot map Prefill Host KV region";
  }

  ~Mapping() {
#if defined(USE_NPU)
    if (!pinned_.empty()) {
      const c10::DeviceGuard guard(device_);
      for (void* address : pinned_) {
        CHECK_EQ(aclrtHostUnregister(address), ACL_SUCCESS)
            << "Cannot unregister Prefill Host KV region";
      }
    }
#endif
    PCHECK(munmap(data_, bytes_) == 0);
    close(descriptor_);
  }

  void* at(int64_t offset) const { return static_cast<char*>(data_) + offset; }

  void pin(int64_t offset, int64_t bytes, bool prefault) {
#if defined(USE_NPU)
    if (!device_.is_cpu()) {
      const c10::DeviceGuard guard(device_);
      void* address = at(offset);
      if (prefault) {
        prefault_host_pages(address, static_cast<size_t>(bytes));
      }
      PCHECK(mlock(address, bytes) == 0) << "Cannot lock Prefill Host KV pages";
      void* mapped = nullptr;
      CHECK_EQ(
          aclrtHostRegister(address, bytes, ACL_HOST_REGISTER_MAPPED, &mapped),
          ACL_SUCCESS)
          << "Cannot register Prefill Host KV pages, bytes=" << bytes;
      pinned_.emplace_back(address);
    }
#else
    static_cast<void>(offset);
    static_cast<void>(bytes);
    static_cast<void>(prefault);
#endif
  }

 private:
  const int32_t descriptor_;
  const int64_t bytes_;
  const torch::Device device_;
  void* data_ = nullptr;
  std::vector<void*> pinned_;
};

PrefillLayerwiseHostPool::PrefillLayerwiseHostPool(ProcessGroup* process_group)
    : process_group_(process_group) {}

PrefillLayerwiseHostPool::~PrefillLayerwiseHostPool() {
  if (local_batch_ != nullptr) {
    pthread_cond_destroy(&local_batch_->condition);
    pthread_mutex_destroy(&local_batch_->mutex);
  }
}

void PrefillLayerwiseHostPool::initialize_batch_state() {
  pthread_mutexattr_t mutex_attributes;
  pthread_condattr_t condition_attributes;
  CHECK_EQ(pthread_mutexattr_init(&mutex_attributes), 0);
  CHECK_EQ(pthread_condattr_init(&condition_attributes), 0);
  if (shared()) {
    CHECK_EQ(
        pthread_mutexattr_setpshared(&mutex_attributes, PTHREAD_PROCESS_SHARED),
        0);
    CHECK_EQ(
        pthread_mutexattr_setrobust(&mutex_attributes, PTHREAD_MUTEX_ROBUST),
        0);
    CHECK_EQ(pthread_condattr_setpshared(&condition_attributes,
                                         PTHREAD_PROCESS_SHARED),
             0);
  }
  CHECK_EQ(pthread_condattr_setclock(&condition_attributes, CLOCK_MONOTONIC),
           0);
  CHECK_EQ(pthread_mutex_init(&batch_->mutex, &mutex_attributes), 0);
  CHECK_EQ(pthread_cond_init(&batch_->condition, &condition_attributes), 0);
  CHECK_EQ(pthread_mutexattr_destroy(&mutex_attributes), 0);
  CHECK_EQ(pthread_condattr_destroy(&condition_attributes), 0);
}

bool PrefillLayerwiseHostPool::is_writer(int64_t layer) const {
  if (layer_is_linear_[static_cast<size_t>(layer)] != 0) {
    return true;
  }
  return shared_layer_ordinal_[static_cast<size_t>(layer)] % rank_count_ ==
         local_rank_;
}

void PrefillLayerwiseHostPool::initialize(
    const std::vector<KVCache>& device_caches,
    int64_t host_memory_bytes,
    int32_t kv_split_rank,
    bool enable_host_restore,
    int64_t blocks,
    int64_t linear_slots,
    const torch::Device& device,
    std::vector<char> layer_is_linear,
    std::vector<int64_t> shared_layer_ordinal) {
  {
    layers_ = static_cast<int64_t>(device_caches.size());
    blocks_ = blocks;
    linear_slots_ = linear_slots;
    layer_is_linear_ = std::move(layer_is_linear);
    shared_layer_ordinal_ = std::move(shared_layer_ordinal);
    CHECK_EQ(layer_is_linear_.size(), static_cast<size_t>(layers_));
    CHECK_EQ(shared_layer_ordinal_.size(), static_cast<size_t>(layers_));
    int32_t descriptor = -1;
    int64_t control_bytes = 0;
    SharedControlLayout control_layout;
    int32_t leader = -1;
    int64_t shared_aligned_bytes = 0;
    int64_t shared_unaligned_bytes = 0;
    int64_t private_aligned_bytes = 0;
    int64_t private_unaligned_bytes = 0;
    std::ostringstream layout;
    layout << enable_host_restore << '|';
    for (int64_t layer = 0; layer < layers_; ++layer) {
      const bool is_linear = layer_is_linear_[static_cast<size_t>(layer)] != 0;
      const KVCache& cache = device_caches[static_cast<size_t>(layer)];
      for (const KVCacheTensor& entry : cache.get_cache_tensors()) {
        const torch::Tensor& tensor = entry.tensor;
        const int64_t aligned = page_aligned_bytes(tensor.nbytes());
        const int64_t raw_bytes = static_cast<int64_t>(tensor.nbytes());
        if (is_linear) {
          CHECK_LE(aligned,
                   std::numeric_limits<int64_t>::max() - private_aligned_bytes);
          private_aligned_bytes += aligned;
          private_unaligned_bytes += raw_bytes;
        } else {
          CHECK_LE(aligned,
                   std::numeric_limits<int64_t>::max() - shared_aligned_bytes);
          shared_aligned_bytes += aligned;
          shared_unaligned_bytes += raw_bytes;
        }
        if (process_group_ != nullptr) {
          CHECK(tensor.is_contiguous());
          layout << static_cast<int32_t>(entry.role) << ':'
                 << static_cast<int32_t>(tensor.scalar_type()) << ':'
                 << tensor.sizes() << ';';
        }
      }
      if (process_group_ != nullptr) {
        layout << '|';
      }
    }
    if (process_group_ != nullptr) {
      ProcessGroup& group = *process_group_;
      std::ifstream boot_file("/proc/sys/kernel/random/boot_id");
      std::string boot_id;
      CHECK(std::getline(boot_file, boot_id) && !boot_id.empty());
      struct stat pid_namespace{};
      PCHECK(stat("/proc/self/ns/pid", &pid_namespace) == 0);
      const int64_t host_tag =
          static_cast<int64_t>(std::hash<std::string>{}(boot_id));
      const int64_t namespace_tag = static_cast<int64_t>(pid_namespace.st_ino);
      const int64_t layout_tag =
          static_cast<int64_t>(std::hash<std::string>{}(layout.str()));
      const auto integer = torch::TensorOptions().dtype(torch::kInt64);
      const auto info = gather_host_metadata(
          group,
          torch::tensor({host_tag,
                         namespace_tag,
                         layout_tag,
                         shared_aligned_bytes,
                         static_cast<int64_t>(kv_split_rank)},
                        integer));
      const auto ranks = info.accessor<int64_t, 2>();
      rank_count_ = 0;
      for (int32_t index = 0; index < group.world_size(); ++index) {
        if (ranks[index][0] != host_tag || ranks[index][1] != namespace_tag ||
            ranks[index][4] != kv_split_rank) {
          continue;
        }
        CHECK(ranks[index][2] == layout_tag &&
              ranks[index][3] == shared_aligned_bytes)
            << "Inconsistent Prefill Host KV layout on local rank " << index;
        if (leader < 0) {
          leader = index;
        }
        if (index == group.rank()) {
          local_rank_ = rank_count_;
        }
        ++rank_count_;
      }
      CHECK_GE(leader, 0);
      CHECK_GT(rank_count_, 0);
      if (shared()) {
        control_layout = compute_shared_control_layout(
            rank_count_,
            layers_,
            blocks_,
            linear_slots_,
            static_cast<int64_t>(sizeof(BatchState)),
            enable_host_restore);
        control_bytes = control_layout.total_control_bytes;
      }
    }
    const bool owner = !shared() || process_group_->rank() == leader;
    const int64_t shared_host_data_bytes = shared() || !device.is_cpu()
                                               ? shared_aligned_bytes
                                               : shared_unaligned_bytes;
    const int64_t private_host_data_bytes =
        device.is_cpu() ? private_unaligned_bytes : private_aligned_bytes;
    const int64_t total_host_bytes =
        shared_host_data_bytes + private_host_data_bytes;
    CHECK_LE(control_bytes,
             std::numeric_limits<int64_t>::max() - shared_host_data_bytes);
    const int64_t mapping_bytes = control_bytes + shared_host_data_bytes;
    LOG(INFO) << "Prefill layerwise Host allocation: blocks=" << blocks_
              << ", linear_slots=" << linear_slots_
              << ", shared_host_bytes=" << shared_host_data_bytes
              << ", private_host_bytes=" << private_host_data_bytes
              << ", host_data_bytes=" << total_host_bytes
              << ", control_bytes=" << control_bytes
              << ", host_cap_bytes=" << host_memory_bytes
              << ", local_host_ranks=" << rank_count_
              << ", kv_split_rank=" << kv_split_rank;
    CHECK(host_memory_bytes == 0 || total_host_bytes <= host_memory_bytes)
        << "Prefill layerwise Host cache requires " << total_host_bytes
        << " bytes for " << blocks_ << " blocks and " << linear_slots_
        << " linear slots, exceeding the configured " << host_memory_bytes
        << " byte cap.";
    if (process_group_ != nullptr) {
      ProcessGroup& group = *process_group_;
      const auto integer = torch::TensorOptions().dtype(torch::kInt64);
      struct stat identity{};
      if (shared() && owner) {
        descriptor = memfd_create("xllm-prefill-host-kv", MFD_CLOEXEC);
        PCHECK(descriptor >= 0) << "Cannot create shared Prefill Host KV";
        PCHECK(ftruncate(descriptor, mapping_bytes) == 0);
        PCHECK(fstat(descriptor, &identity) == 0);
      }
      const auto locations = gather_host_metadata(
          group,
          torch::tensor({static_cast<int64_t>(getpid()),
                         static_cast<int64_t>(descriptor),
                         static_cast<int64_t>(identity.st_dev),
                         static_cast<int64_t>(identity.st_ino)},
                        integer));
      if (shared() && !owner) {
        const auto leader_info = locations.accessor<int64_t, 2>()[leader];
        const std::string path = "/proc/" + std::to_string(leader_info[0]) +
                                 "/fd/" + std::to_string(leader_info[1]);
        descriptor = open(path.c_str(), O_RDWR | O_CLOEXEC);
        PCHECK(descriptor >= 0) << "Cannot open peer Prefill Host KV: " << path;
        PCHECK(fstat(descriptor, &identity) == 0);
        CHECK(static_cast<int64_t>(identity.st_dev) == leader_info[2] &&
              static_cast<int64_t>(identity.st_ino) == leader_info[3] &&
              identity.st_size == mapping_bytes)
            << "Prefill Host KV descriptor does not match the local leader";
      }
    }
    if (shared()) {
      mapping_ = std::make_shared<Mapping>(descriptor, mapping_bytes, device);
      batch_ = static_cast<BatchState*>(mapping_->at(0));
      cohort_blocks_ = static_cast<int64_t*>(
          mapping_->at(control_layout.cohort_blocks_offset));
      read_done_seq_ =
          static_cast<uint64_t*>(mapping_->at(control_layout.read_done_offset));
      write_done_seq_ = static_cast<uint64_t*>(
          mapping_->at(control_layout.write_done_offset));
      read_skipped_seqs_ = static_cast<uint64_t*>(
          mapping_->at(control_layout.read_skipped_offset));
      write_skipped_seqs_ = static_cast<uint64_t*>(
          mapping_->at(control_layout.write_skipped_offset));
      if (enable_host_restore) {
        restore_blocks_ = static_cast<uint64_t*>(
            mapping_->at(control_layout.restore_blocks_offset));
      }
      if (owner) {
        new (batch_) BatchState{};
        initialize_batch_state();
      }
    } else if (enable_host_restore) {
      local_batch_ = std::make_unique<BatchState>();
      batch_ = local_batch_.get();
      local_restore_blocks_.resize(static_cast<size_t>(blocks_), 0);
      restore_blocks_ = local_restore_blocks_.data();
      initialize_batch_state();
    }
    if (enable_host_restore && linear_slots_ > 0) {
      local_linear_restore_slots_.assign(static_cast<size_t>(linear_slots_), 0);
    }
    const auto shared_host_tensor =
        [&](const torch::Tensor& tensor) -> torch::Tensor {
      if (!tensor.defined()) {
        return {};
      }
      if (descriptor < 0) {
        return allocate_host_tensor(tensor, &shared_bytes_);
      }
      const int64_t size = page_aligned_bytes(tensor.nbytes());
      const int64_t offset = control_bytes + shared_bytes_;
      mapping_->pin(offset, size, owner);
      shared_bytes_ += size;
      return torch::from_blob(
          mapping_->at(offset),
          tensor.sizes(),
          [mapping = mapping_](void* /*unused*/) {},
          tensor.options().device(torch::kCPU));
    };
    const auto private_host_tensor =
        [&](const torch::Tensor& tensor) -> torch::Tensor {
      return allocate_host_tensor(tensor, &private_bytes_);
    };
    caches_.reserve(device_caches.size());
    for (int64_t layer = 0; layer < layers_; ++layer) {
      const KVCache& cache = device_caches[static_cast<size_t>(layer)];
      if (layer_is_linear_[static_cast<size_t>(layer)] != 0) {
        caches_.emplace_back(
            make_linear_cache(private_host_tensor(cache.get_conv_cache()),
                              private_host_tensor(cache.get_ssm_cache())));
        continue;
      }
      KVCacheTensors kv{shared_host_tensor(cache.get_k_cache()),
                        shared_host_tensor(cache.get_v_cache())};
      std::optional<torch::Tensor> scale = cache.get_indexer_cache_scale();
      if (scale.has_value()) {
        scale = shared_host_tensor(*scale);
      }
      torch::Tensor host_tail = shared_host_tensor(cache.get_kpool_tail());
      if (host_tail.defined() && owner) {
        reset_kpool_tail_cold(host_tail, /*gate_axis=*/1);
      }
      caches_.emplace_back(make_cache(
          kv, shared_host_tensor(cache.get_index_cache()), scale, host_tail));
    }
    bytes_ = shared_bytes_ + private_bytes_;
    CHECK_EQ(shared_bytes_, shared_host_data_bytes);
    CHECK_EQ(private_bytes_, private_host_data_bytes);
    if (process_group_ != nullptr) {
      gather_host_metadata(*process_group_, torch::ones({1}, torch::kInt64));
    }
  }
  if (!shared()) {
    return;
  }
  CHECK_EQ(caches_.size(), device_caches.size());
  for (size_t layer = 0; layer < caches_.size(); ++layer) {
    const std::vector<KVCacheTensor> host = caches_[layer].get_cache_tensors();
    const std::vector<KVCacheTensor> device =
        device_caches[layer].get_cache_tensors();
    CHECK_EQ(host.size(), device.size());
    for (size_t role = 0; role < host.size(); ++role) {
      CHECK(host[role].role == device[role].role &&
            host[role].tensor.sizes() == device[role].tensor.sizes() &&
            host[role].tensor.strides() == device[role].tensor.strides() &&
            host[role].tensor.scalar_type() ==
                device[role].tensor.scalar_type())
          << "Inconsistent shared Prefill Host KV layout, layer=" << layer;
    }
  }
}

PrefillLayerwiseHostPool::EnterResult PrefillLayerwiseHostPool::enter(
    uint64_t batch_id,
    const std::vector<int64_t>& read_blocks,
    const std::vector<int64_t>& write_blocks,
    const std::vector<int64_t>& read_linear_slots,
    const std::vector<int64_t>& write_linear_slots,
    bool valid) {
  BatchState& state = *batch_;
  const uint64_t seq = ++next_cohort_seq_;
  const size_t slot_index = static_cast<size_t>((seq - 1) % kCohortSlots);
  CohortSlot& slot = state.cohorts[slot_index];
  const int64_t cohort_stride = 2 * blocks_ + 2 * linear_slots_;
  int64_t* batch_reads =
      cohort_blocks_ + static_cast<int64_t>(slot_index) * cohort_stride;
  int64_t* batch_writes = batch_reads + blocks_;
  int64_t* batch_linear_reads = batch_writes + blocks_;
  int64_t* batch_linear_writes = batch_linear_reads + linear_slots_;
  HostBatchLock lock(state.mutex);
  if (!lock.wait(state.condition, [&] {
        return state.failed || !slot.in_use || slot.seq == seq;
      })) {
    LOG(FATAL) << "Timed out entering shared Prefill Host KV batch, batch_id="
               << batch_id << ", seq=" << seq << ", slot_seq=" << slot.seq
               << ", rank=" << local_rank_;
  }
  if (state.failed) {
    return {};
  }
  if (!slot.in_use) {
    slot.in_use = true;
    slot.seq = seq;
    slot.batch_id = batch_id;
    slot.arrivals = 0;
    slot.departures = 0;
    slot.rejected = !valid;
    slot.accepted_seq = 0;
    if (valid) {
      slot.read_size = static_cast<int64_t>(read_blocks.size());
      slot.write_size = static_cast<int64_t>(write_blocks.size());
      slot.read_linear_size = static_cast<int64_t>(read_linear_slots.size());
      slot.write_linear_size = static_cast<int64_t>(write_linear_slots.size());
      std::copy(read_blocks.begin(), read_blocks.end(), batch_reads);
      std::copy(write_blocks.begin(), write_blocks.end(), batch_writes);
      std::copy(read_linear_slots.begin(),
                read_linear_slots.end(),
                batch_linear_reads);
      std::copy(write_linear_slots.begin(),
                write_linear_slots.end(),
                batch_linear_writes);
    } else {
      slot.read_size = 0;
      slot.write_size = 0;
      slot.read_linear_size = 0;
      slot.write_linear_size = 0;
    }
  }
  if (!slot.rejected &&
      (!valid || batch_id != slot.batch_id ||
       static_cast<int64_t>(read_blocks.size()) != slot.read_size ||
       static_cast<int64_t>(write_blocks.size()) != slot.write_size ||
       static_cast<int64_t>(read_linear_slots.size()) !=
           slot.read_linear_size ||
       static_cast<int64_t>(write_linear_slots.size()) !=
           slot.write_linear_size ||
       !std::equal(read_blocks.begin(), read_blocks.end(), batch_reads) ||
       !std::equal(write_blocks.begin(), write_blocks.end(), batch_writes) ||
       !std::equal(read_linear_slots.begin(),
                   read_linear_slots.end(),
                   batch_linear_reads) ||
       !std::equal(write_linear_slots.begin(),
                   write_linear_slots.end(),
                   batch_linear_writes))) {
    slot.rejected = true;
    LOG(ERROR) << "Rejected inconsistent shared Prefill Host KV plan, batch_id="
               << batch_id << ", expected_batch=" << slot.batch_id
               << ", rank=" << local_rank_ << ", valid=" << valid;
  }
  if (++slot.arrivals == rank_count_) {
    if (!slot.rejected) {
      slot.accepted_seq = ++state.next_accepted_seq;
    }
    CHECK_EQ(pthread_cond_broadcast(&state.condition), 0);
  }
  if (!lock.wait(state.condition, [&] {
        return state.failed || slot.arrivals == rank_count_;
      })) {
    LOG(FATAL) << "Shared Prefill Host KV batch lost its cohort, batch_id="
               << slot.batch_id << ", seq=" << seq
               << ", arrivals=" << slot.arrivals;
  }
  if (state.failed) {
    return {};
  }
  const EnterResult result{!slot.rejected, slot.accepted_seq};
  if (++slot.departures == rank_count_) {
    slot.in_use = false;
    CHECK_EQ(pthread_cond_broadcast(&state.condition), 0);
  }
  return result;
}

bool PrefillLayerwiseHostPool::wait_write_ready(
    uint64_t prev_accepted_seq,
    int64_t layer,
    const std::atomic<bool>* cancelled) {
  if (!shared() || prev_accepted_seq == 0 ||
      layer_is_linear_[static_cast<size_t>(layer)] != 0) {
    return true;
  }
  BatchState& state = *batch_;
  HostBatchLock lock(state.mutex);
  const auto is_cancelled = [cancelled] {
    return cancelled != nullptr && cancelled->load(std::memory_order_acquire);
  };
  if (!lock.wait(state.condition, [&] {
        return state.failed || is_cancelled() ||
               write_done_seq_[layer] >= prev_accepted_seq;
      })) {
    LOG(ERROR) << "Timed out waiting for Prefill Host KV write watermark, "
                  "prev_accepted_seq="
               << prev_accepted_seq << ", layer=" << layer
               << ", write_done_seq=" << write_done_seq_[layer];
    return false;
  }
  return !state.failed && !is_cancelled();
}

bool PrefillLayerwiseHostPool::mark_read_complete(uint64_t accepted_seq,
                                                  int64_t layer,
                                                  bool wait_all_readers) {
  if (!shared() || accepted_seq == 0 ||
      layer_is_linear_[static_cast<size_t>(layer)] != 0) {
    return true;
  }
  BatchState& state = *batch_;
  HostBatchLock lock(state.mutex);
  uint64_t* layer_reads = read_done_seq_ + layer * rank_count_;
  uint64_t* my_skipped =
      read_skipped_seqs_ + static_cast<size_t>(local_rank_) * kSkippedRingSize;
  layer_reads[local_rank_] = std::max(layer_reads[local_rank_], accepted_seq);
  advance_past_skipped(layer_reads[local_rank_], my_skipped);
  const auto all_readers_ready = [&] {
    for (int32_t rank = 0; rank < rank_count_; ++rank) {
      if (layer_reads[rank] < accepted_seq) {
        return false;
      }
    }
    return true;
  };
  if (all_readers_ready()) {
    CHECK_EQ(pthread_cond_broadcast(&state.condition), 0);
  }
  if (wait_all_readers && is_writer(layer) && !lock.wait(state.condition, [&] {
        return state.failed || all_readers_ready();
      })) {
    LOG(ERROR) << "Timed out waiting for Prefill Host KV readers, "
                  "accepted_seq="
               << accepted_seq << ", layer=" << layer;
    return false;
  }
  return !state.failed;
}

void PrefillLayerwiseHostPool::mark_write_complete(uint64_t accepted_seq,
                                                   int64_t layer) {
  if (!shared() || accepted_seq == 0 ||
      layer_is_linear_[static_cast<size_t>(layer)] != 0 || !is_writer(layer)) {
    return;
  }
  BatchState& state = *batch_;
  HostBatchLock lock(state.mutex);
  write_done_seq_[layer] = std::max(write_done_seq_[layer], accepted_seq);
  advance_past_skipped(write_done_seq_[layer], write_skipped_seqs_);
  CHECK_EQ(pthread_cond_broadcast(&state.condition), 0);
}

void PrefillLayerwiseHostPool::skip_accepted_batch(uint64_t accepted_seq) {
  if (!shared() || accepted_seq == 0) {
    return;
  }
  BatchState& state = *batch_;
  HostBatchLock lock(state.mutex);
  uint64_t* my_skipped =
      read_skipped_seqs_ + static_cast<size_t>(local_rank_) * kSkippedRingSize;
  my_skipped[accepted_seq % kSkippedRingSize] = accepted_seq;
  write_skipped_seqs_[accepted_seq % kSkippedRingSize] = accepted_seq;
  for (int64_t layer = 0; layer < layers_; ++layer) {
    uint64_t& my_read = read_done_seq_[layer * rank_count_ + local_rank_];
    advance_past_skipped(my_read, my_skipped);
    advance_past_skipped(write_done_seq_[layer], write_skipped_seqs_);
  }
  CHECK_EQ(pthread_cond_broadcast(&state.condition), 0);
}

void PrefillLayerwiseHostPool::register_restore(
    uint64_t batch_id,
    const std::vector<BlockTransferInfo>& transfers) {
  HostBatchLock lock(batch_->mutex);
  CHECK_GT(batch_id, batch_->registered_restore)
      << "Out-of-order H2H restore would invalidate Prefill Host progress";
  batch_->registered_restore = batch_id;
  for (const auto& transfer : transfers) {
    if (transfer.block_type == BlockType::KV && transfer.dst_block_id >= 0 &&
        transfer.dst_block_id < blocks_) {
      restore_blocks_[transfer.dst_block_id] = batch_id;
    }
  }
}

void PrefillLayerwiseHostPool::register_local_linear_restore(
    uint64_t batch_id,
    const std::vector<BlockTransferInfo>& transfers) {
  std::lock_guard<std::mutex> lock(local_linear_mutex_);
  CHECK_GT(batch_id, local_linear_registered_)
      << "Out-of-order H2H linear restore would invalidate Prefill Host "
         "progress";
  local_linear_registered_ = batch_id;
  for (const auto& transfer : transfers) {
    if (transfer.block_type == BlockType::LINEAR &&
        transfer.dst_block_id >= 0 && transfer.dst_block_id < linear_slots_) {
      local_linear_restore_slots_[static_cast<size_t>(transfer.dst_block_id)] =
          batch_id;
    }
  }
}

void PrefillLayerwiseHostPool::publish_restore_layer(uint64_t batch_id,
                                                     int64_t layer) {
  CHECK_GE(layer, 0);
  CHECK_LT(layer, layers_);
  HostBatchLock lock(batch_->mutex);
  batch_->layer_restore = batch_id;
  batch_->restored_layers = layer + 1;
  if (batch_->restored_layers >= layers_) {
    batch_->completed_restore = batch_id;
  }
  CHECK_EQ(pthread_cond_broadcast(&batch_->condition), 0);
}

void PrefillLayerwiseHostPool::publish_local_linear_restore_layer(
    uint64_t batch_id,
    int64_t layer) {
  CHECK_GE(layer, 0);
  CHECK_LT(layer, layers_);
  {
    std::lock_guard<std::mutex> lock(local_linear_mutex_);
    local_linear_layer_batch_ = batch_id;
    local_linear_restored_layers_ = layer + 1;
    if (local_linear_restored_layers_ >= layers_) {
      local_linear_completed_ = batch_id;
    }
  }
  local_linear_cv_.notify_all();
}

void PrefillLayerwiseHostPool::complete_restore(uint64_t batch_id) {
  HostBatchLock lock(batch_->mutex);
  CHECK_GT(batch_id, batch_->completed_restore);
  batch_->completed_restore = batch_id;
  CHECK_EQ(pthread_cond_broadcast(&batch_->condition), 0);
}

void PrefillLayerwiseHostPool::complete_local_linear_restore(
    uint64_t batch_id) {
  {
    std::lock_guard<std::mutex> lock(local_linear_mutex_);
    CHECK_GT(batch_id, local_linear_completed_);
    local_linear_completed_ = batch_id;
  }
  local_linear_cv_.notify_all();
}

PrefillLayerwiseHostPool::RestoreDependencies
PrefillLayerwiseHostPool::restore_dependencies(
    const std::vector<int64_t>& read_blocks,
    const std::vector<int64_t>& write_blocks,
    const std::vector<int64_t>* buffer_blocks) const {
  if (restore_blocks_ == nullptr ||
      (read_blocks.empty() && write_blocks.empty())) {
    return {};
  }
  HostBatchLock lock(batch_->mutex);
  const uint64_t completed = batch_->completed_restore;
  if (completed == batch_->registered_restore) {
    return {};
  }
  const auto dependency = [this,
                           completed](const std::vector<int64_t>& blocks) {
    uint64_t latest = completed;
    for (int64_t block : blocks) {
      latest = std::max(latest, restore_blocks_[block]);
    }
    return latest > completed ? latest : 0;
  };
  const uint64_t read = dependency(read_blocks);
  return {read,
          dependency(write_blocks),
          buffer_blocks == nullptr ? read : dependency(*buffer_blocks)};
}

PrefillLayerwiseHostPool::RestoreDependencies
PrefillLayerwiseHostPool::local_linear_restore_dependencies(
    const std::vector<int64_t>& read_slots,
    const std::vector<int64_t>& write_slots) const {
  if (local_linear_restore_slots_.empty() ||
      (read_slots.empty() && write_slots.empty())) {
    return {};
  }
  std::lock_guard<std::mutex> lock(local_linear_mutex_);
  const uint64_t completed = local_linear_completed_;
  if (completed == local_linear_registered_) {
    return {};
  }
  const auto dependency = [this, completed](const std::vector<int64_t>& slots) {
    uint64_t latest = completed;
    for (int64_t slot : slots) {
      latest = std::max(latest,
                        local_linear_restore_slots_[static_cast<size_t>(slot)]);
    }
    return latest > completed ? latest : 0;
  };
  return {dependency(read_slots), dependency(write_slots), 0};
}

bool PrefillLayerwiseHostPool::restore_ready(
    uint64_t batch_id,
    int64_t layer,
    bool wait,
    const std::atomic<bool>* cancelled) const {
  if (batch_id == 0) {
    return true;
  }
  HostBatchLock lock(batch_->mutex);
  const auto is_cancelled = [cancelled] {
    return cancelled != nullptr && cancelled->load(std::memory_order_acquire);
  };
  const auto ready = [&] {
    return batch_->completed_restore >= batch_id ||
           (batch_->layer_restore == batch_id &&
            batch_->restored_layers > layer);
  };
  if (!wait) {
    return !batch_->failed && !is_cancelled() && ready();
  }
  CHECK(lock.wait(batch_->condition,
                  [&] { return batch_->failed || is_cancelled() || ready(); }))
      << "Cannot release or reuse Prefill Host KV during H2H, batch_id="
      << batch_id << ", layer=" << layer;
  return !batch_->failed && !is_cancelled();
}

bool PrefillLayerwiseHostPool::local_linear_restore_ready(
    uint64_t batch_id,
    int64_t layer,
    bool wait,
    const std::atomic<bool>* cancelled) const {
  if (batch_id == 0) {
    return true;
  }
  std::unique_lock<std::mutex> lock(local_linear_mutex_);
  const auto is_cancelled = [cancelled] {
    return cancelled != nullptr && cancelled->load(std::memory_order_acquire);
  };
  const auto ready = [&] {
    return local_linear_completed_ >= batch_id ||
           (local_linear_layer_batch_ == batch_id &&
            local_linear_restored_layers_ > layer);
  };
  if (!wait) {
    return !local_linear_failed_ && !is_cancelled() && ready();
  }
  CHECK(local_linear_cv_.wait_for(
      lock,
      std::chrono::milliseconds(kCopyStreamTimeoutMs),
      [&] { return local_linear_failed_ || is_cancelled() || ready(); }))
      << "Cannot release or reuse Prefill Host LINEAR cache during H2H, "
         "batch_id="
      << batch_id << ", layer=" << layer;
  return !local_linear_failed_ && !is_cancelled();
}

void PrefillLayerwiseHostPool::wait_for_restore_completion(
    uint64_t batch_id) const {
  if (batch_id == 0) {
    return;
  }
  // Failure releases consumers, but H2H can still be writing the pool. A
  // timed-out cleanup must stop before those pages can be recycled.
  HostBatchLock lock(batch_->mutex);
  CHECK(lock.wait(batch_->condition,
                  [&] { return batch_->completed_restore >= batch_id; }))
      << "Cannot release Prefill Host KV during H2H, batch_id=" << batch_id;
}

void PrefillLayerwiseHostPool::wait_for_local_linear_restore_completion(
    uint64_t batch_id) const {
  if (batch_id == 0 || local_linear_restore_slots_.empty()) {
    return;
  }
  std::unique_lock<std::mutex> lock(local_linear_mutex_);
  CHECK(local_linear_cv_.wait_for(
      lock,
      std::chrono::milliseconds(kCopyStreamTimeoutMs),
      [&] { return local_linear_completed_ >= batch_id; }))
      << "Cannot release Prefill Host LINEAR cache during H2H, batch_id="
      << batch_id;
}

void PrefillLayerwiseHostPool::notify_all() {
  if (batch_ != nullptr) {
    HostBatchLock lock(batch_->mutex);
    CHECK_EQ(pthread_cond_broadcast(&batch_->condition), 0);
  }
  local_linear_cv_.notify_all();
}

void PrefillLayerwiseHostPool::fail() {
  if (batch_ != nullptr) {
    HostBatchLock lock(batch_->mutex);
    batch_->failed = true;
    CHECK_EQ(pthread_cond_broadcast(&batch_->condition), 0);
  }
  {
    std::lock_guard<std::mutex> lock(local_linear_mutex_);
    local_linear_failed_ = true;
  }
  local_linear_cv_.notify_all();
}

PrefillLayerwiseKVCache::PrefillLayerwiseKVCache(
    const KVCacheShape& shape,
    const KVCacheCreateOptions& options,
    int32_t reuse_window,
    int64_t host_memory_bytes,
    std::vector<KVCache>& device_caches,
    ProcessGroup* host_group,
    int32_t kv_split_size,
    int32_t kv_split_rank,
    bool enable_host_restore,
    std::unique_ptr<BatchMemcpy> batch_memcpy)
    : host_pool_(host_group),
      kv_split_size_(kv_split_size),
      block_count_(shape.key_cache_shape().at(0)),
      ssm_checkpoint_stride_(
          std::max<int64_t>(shape.linear_ssm_checkpoint_stride(), 1)),
      device_(options.device()) {
  // These are startup allocation invariants, not request validation.
  CHECK(device_caches.empty());
  CHECK_GT(options.num_layers(), 0);
  CHECK_GT(reuse_window, 0);
  CHECK_GE(host_memory_bytes, 0);
  CHECK_GT(block_count_, 0);
  CHECK_GT(kv_split_size_, 0);
  CHECK_GE(kv_split_rank, 0);
  CHECK_LT(kv_split_rank, kv_split_size_);
  CHECK(!shape.has_grouped_cache_layout());
  CHECK(!options.enable_kv_cache_quant());
  CHECK(options.layer_cache_owned().empty());

  const bool enable_linear = options.enable_linear_attention();
  const bool has_kpool_tail = shape.has_kpool_tail_shape();
  if (enable_linear) {
    CHECK(shape.has_conv_cache_shape() && shape.has_ssm_cache_shape())
        << "Linear-attention prefill layerwise cache requires conv and SSM "
           "shapes.";
    linear_slot_count_ = shape.conv_cache_shape().at(0);
    CHECK_GT(linear_slot_count_, 0);
    CHECK_EQ(shape.ssm_cache_shape().at(0),
             linear_slot_count_ * ssm_checkpoint_stride_);
  }
  if (has_kpool_tail) {
    CHECK(!options.enable_indexer_cache_quant());
    CHECK_EQ(options.dtype(), torch::kBFloat16);
    CHECK_EQ(shape.kpool_tail_shape().size(), 4u);
    CHECK_EQ(shape.kpool_tail_shape().at(1), 2);
    if (linear_slot_count_ > 0) {
      CHECK_EQ(shape.kpool_tail_shape().at(0), linear_slot_count_);
    } else {
      linear_slot_count_ = shape.kpool_tail_shape().at(0);
      CHECK_GT(linear_slot_count_, 0);
    }
  }
  if (has_kpool_tail) {
    kpool_tail_reset_batch_ids_.resize(static_cast<size_t>(linear_slot_count_));
    std::vector<int64_t> cold_shape = shape.kpool_tail_shape();
    cold_shape[0] = 1;
    kpool_tail_cold_template_ = allocate_device_tensor(cold_shape,
                                                       kpool_tail_scalar_type(),
                                                       device_,
                                                       options,
                                                       /*force_nd=*/true);
    reset_kpool_tail_cold(kpool_tail_cold_template_, /*gate_axis=*/1);
  }

  const int64_t layers = options.num_layers();
  const std::vector<bool>& index_mask = options.indexer_cache_enabled_layers();
  CHECK(index_mask.empty() || index_mask.size() == static_cast<size_t>(layers));
  layout_ = build_prefill_layerwise_layout(layers,
                                           reuse_window,
                                           enable_linear,
                                           options.full_attention_interval(),
                                           options.layer_types(),
                                           shape.has_index_cache_shape(),
                                           index_mask);
  layer_has_index_.resize(static_cast<size_t>(layers), 0);
  for (int64_t layer = 0; layer < layers; ++layer) {
    const size_t idx = static_cast<size_t>(layer);
    layer_has_index_[idx] =
        (!layout_.layer_is_linear[idx] && shape.has_index_cache_shape() &&
         (index_mask.empty() || index_mask[idx]))
            ? 1
            : 0;
  }

  const auto record_device_tensors = [&](const KVCache& cache,
                                         const char* kind,
                                         size_t slot) {
    for (const KVCacheTensor& tensor : cache.get_cache_tensors()) {
      if (kv_split_size_ > 1 &&
          tensor.group_id == cache_group_id(BlockType::KV)) {
        CHECK_EQ(fold_tensor_rows_for_transfer(
                     tensor.tensor, tensor.role, /*replicated_block_pages=*/1)
                     .size(0),
                 block_count_)
            << "Invalid folded Prefill KV row count: kind=" << kind
            << ", slot=" << slot << ", role=" << tensor.role.to_string()
            << ", shape=" << tensor.tensor.sizes()
            << ", kv_split_size=" << kv_split_size_;
      }
      device_bytes_ += static_cast<int64_t>(tensor.tensor.nbytes());
    }
  };

  slots_.reserve(static_cast<size_t>(layout_.physical_full_buffers +
                                     layout_.physical_linear_buffers));
  for (int64_t slot = 0; slot < layout_.physical_full_buffers; ++slot) {
    KVCacheTensors kv;
    kv.key_cache = allocate_device_tensor(
        shape.key_cache_shape(), options.dtype(), device_, options);
    if (shape.has_value_cache_shape()) {
      kv.value_cache = allocate_device_tensor(
          shape.value_cache_shape(), options.dtype(), device_, options);
    }
    torch::Tensor index;
    std::optional<torch::Tensor> scale;
    torch::Tensor kpool_tail;
    if (layout_.full_slot_has_index[static_cast<size_t>(slot)] != 0) {
      index = allocate_device_tensor(
          shape.index_cache_shape(),
          options.enable_indexer_cache_quant() ? torch::kChar : options.dtype(),
          device_,
          options);
      if (options.enable_indexer_cache_quant()) {
        CHECK(shape.has_index_cache_scale_shape());
        scale = allocate_device_tensor(shape.index_cache_scale_shape(),
                                       torch::kFloat16,
                                       device_,
                                       options,
                                       /*force_nd=*/true);
      }
      if (has_kpool_tail) {
        kpool_tail = allocate_device_tensor(shape.kpool_tail_shape(),
                                            kpool_tail_scalar_type(),
                                            device_,
                                            options,
                                            /*force_nd=*/true);
        reset_kpool_tail_cold(kpool_tail, /*gate_axis=*/1);
      }
    }
    slots_.emplace_back(make_cache(kv, index, scale, kpool_tail));
    record_device_tensors(slots_.back(), "full", static_cast<size_t>(slot));
  }

  for (int64_t slot = 0; slot < layout_.physical_linear_buffers; ++slot) {
    torch::Tensor conv = allocate_device_tensor(shape.conv_cache_shape(),
                                                options.dtype(),
                                                device_,
                                                options,
                                                /*force_nd=*/true);
    conv.zero_();
    torch::Tensor ssm = allocate_device_tensor(shape.ssm_cache_shape(),
                                               options.ssm_dtype(),
                                               device_,
                                               options,
                                               /*force_nd=*/true);
    ssm.zero_();
    slots_.emplace_back(make_linear_cache(conv, ssm));
    record_device_tensors(slots_.back(), "linear", static_cast<size_t>(slot));
  }
  slot_fences_.resize(slots_.size());

  device_caches.reserve(static_cast<size_t>(layers));
  for (int64_t layer = 0; layer < layers; ++layer) {
    const size_t idx = static_cast<size_t>(layer);
    const int32_t slot = static_cast<int32_t>(
        layout_.layer_is_linear[idx] != 0
            ? layout_.physical_full_buffers + layout_.buffer_index[idx]
            : layout_.buffer_index[idx]);
    device_caches.emplace_back(layer_cache_for_slot(layer, slot));
  }

  host_pool_.initialize(device_caches,
                        host_memory_bytes,
                        kv_split_rank,
                        enable_host_restore,
                        block_count_,
                        linear_slot_count_,
                        device_,
                        layout_.layer_is_linear,
                        layout_.shared_layer_ordinal);

  if (!device_.is_cpu()) {
    Device platform_device(device_);
    if (batch_memcpy != nullptr) {
      batch_memcpy_ = std::move(batch_memcpy);
    } else {
#if defined(USE_NPU)
      batch_memcpy_ = create_batch_memcpy(platform_device);
#endif
    }
    CHECK(batch_memcpy_ != nullptr);
    load_stream_ = platform_device.get_stream_from_pool(kCopyStreamTimeoutMs);
    save_stream_ = platform_device.get_stream_from_pool(kCopyStreamTimeoutMs);
  } else if (batch_memcpy != nullptr) {
    batch_memcpy_ = std::move(batch_memcpy);
  }
  if (batch_memcpy_ != nullptr || enable_host_restore) {
    copy_workers_ = std::make_unique<ThreadPool>(
        1,
        [dev = device_] {
          if (!dev.is_cpu()) {
            Device(dev).set_device();
          }
        },
        /*cpu_binding=*/false,
        "prefill-kv-copy");
  }
  if (batch_memcpy_ != nullptr) {
    loader_thread_ =
        std::thread([this, dev = device_]() { this->loader_loop(dev); });
  }
  LOG(INFO) << "Prefill layerwise KV cache: layers=" << layers
            << ", reuse_window=" << reuse_window
            << ", physical_full_buffers=" << layout_.physical_full_buffers
            << ", physical_linear_buffers=" << layout_.physical_linear_buffers
            << ", linear_slots=" << linear_slot_count_
            << ", device_bytes=" << device_bytes_
            << ", visible_host_bytes=" << host_bytes() << ", unique_host_bytes="
            << (host_pool_.local_rank_ == 0 ? host_bytes() : 0)
            << ", local_host_ranks=" << host_pool_.rank_count_
            << ", kv_split_size=" << kv_split_size_
            << ", kv_split_rank=" << kv_split_rank << ", PD PUSH source=Device";
}

PrefillLayerwiseKVCache::~PrefillLayerwiseKVCache() {
  abort();
  stop_loader_thread();
  copy_workers_.reset();
}

void PrefillLayerwiseKVCache::resolve_restore_dependencies(
    PrefillLayerwiseForwardContext& context,
    PrefillLayerwiseForwardContext::InitialHostLoadPlan* plan) const {
  const auto dependencies = host_pool_.restore_dependencies(
      context.read_blocks_,
      context.write_blocks_,
      plan->layout == nullptr ? nullptr : &plan->buffer_pool_blocks);
  context.read_restore_dependency_ = dependencies.read;
  context.write_restore_dependency_ = dependencies.write;
  plan->buffer_pool_dependency = dependencies.buffer;

  const auto linear_dependencies = host_pool_.local_linear_restore_dependencies(
      context.read_linear_slots_, context.write_linear_slots_);
  context.read_linear_restore_dependency_ = linear_dependencies.read;
  context.write_linear_restore_dependency_ = linear_dependencies.write;
}

void PrefillLayerwiseKVCache::stop_loader_thread() {
  {
    std::lock_guard<std::mutex> lock(loader_mutex_);
    loader_stop_ = true;
  }
  loader_cv_.notify_all();
  if (loader_thread_.joinable()) {
    loader_thread_.join();
  }
}

void PrefillLayerwiseKVCache::loader_loop(torch::Device device) {
  if (!device.is_cpu()) {
    Device(device).set_device();
  }
  torch::InferenceMode inference_guard;
  while (true) {
    std::shared_ptr<PrefillLayerwiseForwardContext> context;
    {
      std::unique_lock<std::mutex> lock(loader_mutex_);
      loader_cv_.wait(
          lock, [this] { return loader_stop_ || !loader_queue_.empty(); });
      if (loader_stop_ && loader_queue_.empty()) {
        break;
      }
      context = std::move(loader_queue_.front());
      loader_queue_.pop_front();
      context->loader_started_ = true;
    }
    process_context_loads(context);
  }
}

void PrefillLayerwiseKVCache::process_context_loads(
    const std::shared_ptr<PrefillLayerwiseForwardContext>& context) {
  const int64_t layers = static_cast<int64_t>(size());

  bool enter_ok =
      context->local_valid_ && !failed_ && !context->is_cancelled_or_aborted();
  if (host_pool_.shared()) {
    if (failed_) {
      enter_ok = false;
    } else {
      const auto enter_result = host_pool_.enter(context->batch_id_,
                                                 context->read_blocks_,
                                                 context->write_blocks_,
                                                 context->read_linear_slots_,
                                                 context->write_linear_slots_,
                                                 enter_ok);
      context->set_accepted_seq(enter_result.accepted_seq);
      enter_ok = enter_result.accepted && enter_ok;
    }
  }
  if (enter_ok) {
    // Query restore dependencies after host_pool_.enter() so rank 0 has
    // already registered this batch's H2H restore in the shared pool.
    resolve_restore_dependencies(*context, context->initial_plan_.get());
  }
  context->fulfill_enter(enter_ok);
  if (!enter_ok) {
    context->fulfill_remaining_loads(0, false);
    return;
  }

  auto& plan = *context->initial_plan_;
  const uint64_t accepted_seq = context->accepted_seq();
  for (int64_t layer = 0; layer < layers; ++layer) {
    if (failed_ || context->is_cancelled_or_aborted()) {
      context->fulfill_remaining_loads(layer, false);
      return;
    }
    const size_t idx = static_cast<size_t>(layer);
    const bool is_linear = layout_.layer_is_linear[idx] != 0;
    const int64_t prev_layer = context->prev_in_batch_[idx];
    const bool is_initial = prev_layer < 0;

    // 1. Wait for physical Device slot release fence (cross-batch or
    // intra-batch predecessor sharing this physical slot).
    if (is_initial) {
      const int32_t slot = context->layer_slots_[idx];
      const auto& fence =
          context->saved_slot_fences_[static_cast<size_t>(slot)];
      if (fence.ctx != nullptr &&
          !fence.ctx->wait_layer_released(fence.layer, context.get())) {
        context->fulfill_remaining_loads(layer, false);
        return;
      }
    } else {
      if (!context->wait_layer_released(prev_layer, context.get())) {
        context->fulfill_remaining_loads(layer, false);
        return;
      }
    }

    if (failed_ || context->is_cancelled_or_aborted()) {
      context->fulfill_remaining_loads(layer, false);
      return;
    }

    // 2. Wait for HostPool RAW hazard (previous batch's D2H of this layer).
    if (is_linear) {
      if (!context->read_linear_slots_.empty()) {
        for (const auto& prev_writer : context->raw_prev_linear_contexts_) {
          if (!prev_writer->wait_layer_save(layer, context.get())) {
            context->fulfill_remaining_loads(layer, false);
            return;
          }
        }
      }
    } else {
      const bool use_direct =
          is_initial && plan.layout != nullptr && !plan.direct_blocks.empty();
      const std::vector<int64_t>& pool_blocks =
          (is_initial && plan.layout != nullptr) ? plan.buffer_pool_blocks
                                                 : context->read_blocks_;
      const bool reads_host_pool =
          !pool_blocks.empty() || !context->kpool_read_slots_.empty();
      if (reads_host_pool) {
        if (host_pool_.shared()) {
          if (accepted_seq > 1 &&
              !host_pool_.wait_write_ready(
                  accepted_seq - 1, layer, &context->cancel_or_abort_)) {
            context->fulfill_remaining_loads(layer, false);
            return;
          }
        } else {
          for (const auto& prev_writer : context->raw_prev_full_contexts_) {
            if (!prev_writer->wait_layer_save(layer, context.get())) {
              context->fulfill_remaining_loads(layer, false);
              return;
            }
          }
        }
      }
      if (failed_ || context->is_cancelled_or_aborted()) {
        context->fulfill_remaining_loads(layer, false);
        return;
      }
      // 3a. Execute H2D copies for full-attention layer.
      bool ok = true;
      if (use_direct) {
        ok = context->copy_layer(
            layer, /*load=*/true, plan.direct_blocks, {}, {}, &plan);
      }
      if (ok && reads_host_pool) {
        const uint64_t restore_dep = is_initial
                                         ? plan.buffer_pool_dependency
                                         : context->read_restore_dependency_;
        if (!pool_blocks.empty()) {
          ok = host_pool_.restore_ready(
              restore_dep, layer, /*wait=*/true, &context->cancel_or_abort_);
        }
        if (ok) {
          ok = context->copy_layer(layer,
                                   /*load=*/true,
                                   pool_blocks,
                                   {},
                                   context->kpool_read_slots_);
        }
      }
      context->fulfill_load(layer, ok);
      if (!ok) {
        context->fulfill_remaining_loads(layer + 1, false);
        return;
      }
      continue;
    }

    if (failed_ || context->is_cancelled_or_aborted()) {
      context->fulfill_remaining_loads(layer, false);
      return;
    }

    // 3b. Execute H2D copies for linear-attention layer.
    bool ok = true;
    if (!context->read_linear_slots_.empty()) {
      ok = context->layer_restore_ready(layer, /*wait=*/true) &&
           context->copy_layer(
               layer, /*load=*/true, {}, context->read_linear_slots_, {});
    }
    context->fulfill_load(layer, ok);
    if (!ok) {
      context->fulfill_remaining_loads(layer + 1, false);
      return;
    }
  }
}

uint32_t PrefillLayerwiseKVCache::size() const {
  return static_cast<uint32_t>(host_caches().size());
}

KVCache PrefillLayerwiseKVCache::layer_cache_for_slot(int64_t layer_index,
                                                      int32_t slot) const {
  CHECK_GE(layer_index, 0);
  CHECK_LT(static_cast<size_t>(layer_index), layer_has_index_.size());
  CHECK_GE(slot, 0);
  CHECK_LT(static_cast<size_t>(slot), slots_.size());
  const size_t idx = static_cast<size_t>(layer_index);
  const KVCache& slot_cache = slots_[static_cast<size_t>(slot)];
  if (layout_.layer_is_linear[idx] != 0) {
    CHECK_GE(slot, layout_.physical_full_buffers);
    return make_linear_cache(slot_cache.get_conv_cache(),
                             slot_cache.get_ssm_cache());
  }
  CHECK_LT(slot, layout_.physical_full_buffers);
  const bool has_index = layer_has_index_[idx] != 0;
  CHECK(!has_index || slot_cache.get_index_cache().defined())
      << "Prefill KV physical slot missing index tensor: layer=" << layer_index
      << ", slot=" << slot;
  const KVCacheTensors device_kv{slot_cache.get_k_cache(),
                                 slot_cache.get_v_cache()};
  const torch::Tensor index =
      has_index ? slot_cache.get_index_cache() : torch::Tensor{};
  const std::optional<torch::Tensor> scale =
      has_index ? slot_cache.get_indexer_cache_scale() : std::nullopt;
  const torch::Tensor kpool_tail =
      has_index ? slot_cache.get_kpool_tail() : torch::Tensor{};
  return make_cache(device_kv, index, scale, kpool_tail);
}

KVCache PrefillLayerwiseKVCache::layer_cache(
    const PrefillLayerwiseForwardContext& context,
    int64_t layer_index) const {
  CHECK_EQ(context.owner_, this);
  CHECK_GE(layer_index, 0);
  CHECK_LT(static_cast<size_t>(layer_index), context.layer_slots_.size());
  return layer_cache_for_slot(
      layer_index, context.layer_slots_[static_cast<size_t>(layer_index)]);
}

KVCache PrefillLayerwiseKVCache::active_layer_cache(int64_t layer_index) const {
  std::shared_ptr<PrefillLayerwiseForwardContext> ctx;
  {
    std::lock_guard<std::mutex> lock(active_context_mutex_);
    ctx = active_context_;
  }
  CHECK(ctx != nullptr) << "No active PrefillLayerwiseForwardContext";
  return layer_cache(*ctx, layer_index);
}

void PrefillLayerwiseKVCache::require_usable() const {
  if (failed_) {
    LOG(FATAL) << "Prefill layerwise KV cache failed and cannot be reused; "
                  "restart the worker before serving more prefills.";
  }
}

void PrefillLayerwiseKVCache::register_host_restore(
    uint64_t batch_id,
    const std::vector<BlockTransferInfo>& transfers) {
  if (host_pool_.restore_blocks_ != nullptr && owns_host_pool_restore()) {
    host_pool_.register_restore(batch_id, transfers);
  }
  if (!host_pool_.local_linear_restore_slots_.empty()) {
    host_pool_.register_local_linear_restore(batch_id, transfers);
  }
  if (kpool_tail_reset_batch_ids_.empty()) {
    return;
  }
  std::lock_guard<std::mutex> lock(kpool_tail_mutex_);
  for (const BlockTransferInfo& transfer : transfers) {
    if (transfer.transfer_type == TransferType::H2D &&
        transfer.block_type == BlockType::LINEAR &&
        transfer.dst_block_id >= 0 &&
        transfer.dst_block_id < linear_slot_count_) {
      uint64_t& reset_batch_id =
          kpool_tail_reset_batch_ids_[static_cast<size_t>(
              transfer.dst_block_id)];
      reset_batch_id = std::max(reset_batch_id, batch_id);
    }
  }
}

void PrefillLayerwiseKVCache::publish_host_restore_layer(uint64_t batch_id,
                                                         int64_t layer) {
  if (owns_host_pool_restore()) {
    host_pool_.publish_restore_layer(batch_id, layer);
  }
  if (linear_slot_count_ > 0) {
    host_pool_.publish_local_linear_restore_layer(batch_id, layer);
  }
}

void PrefillLayerwiseKVCache::complete_host_restore(uint64_t batch_id) {
  if (owns_host_pool_restore()) {
    host_pool_.complete_restore(batch_id);
  }
  if (linear_slot_count_ > 0) {
    host_pool_.complete_local_linear_restore(batch_id);
  }
}

void PrefillLayerwiseKVCache::fail_host_restore() { host_pool_.fail(); }

std::shared_ptr<PrefillLayerwiseForwardContext>
PrefillLayerwiseKVCache::extract_and_enqueue(const ModelInputParams& params,
                                             int64_t block_size,
                                             bool expect_push,
                                             bool allow_sync_restore,
                                             bool stream_valid) {
  require_usable();
  if (!params.block_copy.swap_blocks.empty()) {
    LOG(ERROR) << "Prefill layerwise KV offload does not support beam-search "
                  "block copy, batch_id="
               << params.meta.batch_id;
    return enqueue_async(
        {}, {}, {}, expect_push, &params, /*metadata_valid=*/false);
  }
  std::vector<int64_t> read_blocks;
  std::vector<int64_t> write_blocks;
  LinearBatchSlots linear_slots;
  const torch::Tensor& tables = params.attention.host.block_tables;
  const std::vector<int32_t>& kv_lengths = params.attention.host.kv_seq_lens;
  const std::vector<int32_t>& q_lengths = params.attention.host.q_seq_lens;
  // Untrusted batch metadata is rejected before the first KV DMA submission.
  bool valid = stream_valid && block_size > 0 &&
               params.meta.batch_forward_type.no_decode() && tables.defined() &&
               tables.device().is_cpu() && tables.dim() == 2 &&
               tables.scalar_type() == torch::kInt32 &&
               tables.is_contiguous() &&
               tables.size(0) == static_cast<int64_t>(kv_lengths.size()) &&
               q_lengths.size() == kv_lengths.size();
  if (valid) {
    const int64_t logical_block_size = block_size * kv_split_size_;
    const auto block_ids = tables.accessor<int32_t, 2>();
    read_blocks.reserve(static_cast<size_t>(tables.numel()));
    write_blocks.reserve(static_cast<size_t>(tables.numel()));
    for (size_t row = 0; row < kv_lengths.size(); ++row) {
      const int64_t kv_length = kv_lengths[row];
      const int64_t q_length = q_lengths[row];
      const int64_t count =
          (kv_length + logical_block_size - 1) / logical_block_size;
      if (q_length < 0 || kv_length < q_length || count > tables.size(1)) {
        valid = false;
        break;
      }
      const int64_t prefix_length = kv_length - q_length;
      const int64_t first_write_block = prefix_length / logical_block_size;
      const bool first_write_block_has_prefix =
          prefix_length % logical_block_size != 0;
      for (int64_t col = 0; col < count; ++col) {
        // Blocks after the first write block contain only this batch's tokens,
        // so attention writes them before reading and an H2D load would move
        // data that is never observed.
        if (col < first_write_block ||
            (col == first_write_block && first_write_block_has_prefix)) {
          read_blocks.emplace_back(block_ids[row][col]);
        }
        if (q_length > 0 && col >= first_write_block) {
          write_blocks.emplace_back(block_ids[row][col]);
        }
      }
    }
  }
  const std::vector<int32_t>& write_ids = params.embedding.linear_state_ids;
  if (valid && linear_slot_count_ > 0 && !write_ids.empty()) {
    const std::vector<int32_t>& read_ids =
        params.embedding.linear_state_read_ids.empty()
            ? write_ids
            : params.embedding.linear_state_read_ids;
    const auto& validity_mask = params.linear_state_validity_mask;
    if (read_ids.size() != write_ids.size() ||
        validity_mask.size() < write_ids.size() ||
        validity_mask.size() % write_ids.size() != 0) {
      valid = false;
    } else {
      const size_t repeat = validity_mask.size() / write_ids.size();
      linear_slots.read_slots.reserve(write_ids.size());
      linear_slots.write_slots.reserve(write_ids.size());
      linear_slots.cold_slots.reserve(write_ids.size());
      for (size_t row = 0; row < write_ids.size(); ++row) {
        const int32_t write_id = write_ids[row];
        const int32_t read_id = read_ids[row];
        const int64_t validity = validity_mask[row * repeat];
        if (write_id < kPaddingLinearStateId ||
            write_id >= linear_slot_count_ || read_id < kPaddingLinearStateId ||
            read_id >= linear_slot_count_ ||
            (write_id == kPaddingLinearStateId) !=
                (read_id == kPaddingLinearStateId) ||
            (validity != 0 && validity != 1)) {
          valid = false;
          break;
        }
        if (write_id == kPaddingLinearStateId) {
          continue;
        }
        linear_slots.write_slots.emplace_back(write_id);
        if (validity == 1) {
          linear_slots.read_slots.emplace_back(read_id);
        } else {
          linear_slots.cold_slots.emplace_back(write_id);
        }
      }
    }
  }
  const uint64_t batch_id = params.meta.batch_id;
  const bool restore_batch =
      params.parallel.layer_wise_load_synchronizer != nullptr &&
      params.parallel.layer_wise_load_batch_id == batch_id;
  const HostBackedKVRestore* direct =
      restore_batch ? params.parallel.host_backed_restore.get() : nullptr;
  if (restore_batch && params.parallel.host_restore_rejected) {
    valid = false;
  }
  if (restore_batch && direct == nullptr &&
      !params.parallel.host_restore_rejected) {
    if (!allow_sync_restore || !params.synchronize_layer(0)) {
      LOG(ERROR) << "Failed to restore logical Prefill KV from Host, batch_id="
                 << batch_id;
      valid = false;
    }
  }
  if (!valid) {
    LOG(ERROR) << "Invalid prefill layerwise KV metadata, batch_id="
               << batch_id;
  }
  return enqueue_async(std::move(read_blocks),
                       std::move(write_blocks),
                       std::move(linear_slots),
                       expect_push,
                       &params,
                       valid);
}

std::shared_ptr<PrefillLayerwiseForwardContext>
PrefillLayerwiseKVCache::submit_async(const ModelInputParams& params,
                                      int64_t block_size,
                                      bool expect_push) {
  return extract_and_enqueue(
      params, block_size, expect_push, /*allow_sync_restore=*/false);
}

std::shared_ptr<PrefillLayerwiseForwardContext>
PrefillLayerwiseKVCache::submit_async(std::vector<int64_t> read_blocks,
                                      std::vector<int64_t> write_blocks,
                                      bool expect_push,
                                      uint64_t batch_id) {
  return enqueue_async(std::move(read_blocks),
                       std::move(write_blocks),
                       {},
                       expect_push,
                       /*params=*/nullptr,
                       /*metadata_valid=*/true,
                       batch_id);
}

std::shared_ptr<PrefillLayerwiseForwardContext>
PrefillLayerwiseKVCache::enqueue_async(std::vector<int64_t> read_blocks,
                                       std::vector<int64_t> write_blocks,
                                       LinearBatchSlots linear_slots,
                                       bool expect_push,
                                       const ModelInputParams* params,
                                       bool metadata_valid,
                                       uint64_t explicit_batch_id) {
  require_usable();
  normalize_blocks(&read_blocks);
  normalize_blocks(&write_blocks);
  normalize_blocks(&linear_slots.read_slots);
  normalize_blocks(&linear_slots.write_slots);
  normalize_blocks(&linear_slots.cold_slots);
  const auto valid_blocks = [this](const std::vector<int64_t>& blocks) {
    return blocks.empty() ||
           (blocks.front() >= 0 && blocks.back() < block_count_);
  };
  const auto valid_linear_slots = [this](const std::vector<int64_t>& slots) {
    return slots.empty() ||
           (slots.front() > 0 && slots.back() < linear_slot_count_);
  };
  bool valid = metadata_valid && !failed_ && valid_blocks(read_blocks) &&
               valid_blocks(write_blocks) &&
               valid_linear_slots(linear_slots.read_slots) &&
               valid_linear_slots(linear_slots.write_slots) &&
               valid_linear_slots(linear_slots.cold_slots);
  if (!valid) {
    LOG(ERROR) << "Invalid prefill layerwise KV batch: failed=" << failed_
               << ", block_count=" << block_count_;
  }

  const int64_t layers = static_cast<int64_t>(size());
  const uint64_t batch_id =
      params == nullptr ? explicit_batch_id : params->meta.batch_id;
  const bool restore_batch =
      params != nullptr &&
      params->parallel.layer_wise_load_synchronizer != nullptr &&
      params->parallel.layer_wise_load_batch_id == batch_id;
  const HostBackedKVRestore* direct =
      restore_batch ? params->parallel.host_backed_restore.get() : nullptr;

  auto plan =
      std::make_shared<PrefillLayerwiseForwardContext::InitialHostLoadPlan>();
  std::shared_ptr<PrefillLayerwiseForwardContext> context;

  {
    std::lock_guard<std::mutex> state_lock(state_mutex_);
    const int32_t start_full_cursor = next_full_slot_cursor_;
    const int32_t start_linear_cursor = next_linear_slot_cursor_;
    int32_t full_cursor = start_full_cursor;
    int32_t linear_cursor = start_linear_cursor;
    std::vector<int32_t> layer_slots(static_cast<size_t>(layers), 0);
    std::vector<int64_t> prev_in_batch(static_cast<size_t>(layers), -1);
    std::vector<int64_t> last_in_batch_owner(slots_.size(), -1);
    for (int64_t layer = 0; layer < layers; ++layer) {
      const size_t idx = static_cast<size_t>(layer);
      int32_t slot = 0;
      if (layout_.layer_is_linear[idx] != 0) {
        slot =
            static_cast<int32_t>(layout_.physical_full_buffers) + linear_cursor;
        linear_cursor = static_cast<int32_t>((linear_cursor + 1) %
                                             layout_.physical_linear_buffers);
      } else {
        slot = full_cursor;
        full_cursor = static_cast<int32_t>((full_cursor + 1) %
                                           layout_.physical_full_buffers);
      }
      layer_slots[idx] = slot;
      prev_in_batch[idx] = last_in_batch_owner[static_cast<size_t>(slot)];
      last_in_batch_owner[static_cast<size_t>(slot)] = layer;
    }

    context.reset(new PrefillLayerwiseForwardContext(this,
                                                     start_full_cursor,
                                                     start_linear_cursor,
                                                     std::move(layer_slots),
                                                     std::move(prev_in_batch),
                                                     batch_memcpy_ != nullptr));
    context->batch_id_ = batch_id;
    context->restore_batch_id_ = direct != nullptr ? batch_id : 0;
    context->expect_push_ = expect_push;
    context->push_finished_ = !expect_push;

    if (valid && direct != nullptr && direct->layout != nullptr) {
      // Use inline groups() rather than out-of-line find_group() so
      // libkv_cache does not introduce a reverse symbol dependency on
      // libkv_cache_transfer.
      const auto is_kv_group = [&](int32_t group_id) -> bool {
        for (const HostKVGroupLayout& group : direct->layout->groups()) {
          if (group.group_id == group_id) {
            return is_group_block_type(group, BlockType::KV);
          }
        }
        return false;
      };
      plan->direct_blocks.reserve(direct->mappings.size());
      for (const HostKVMapping& mapping : direct->mappings) {
        if (is_kv_group(mapping.group_id) &&
            std::binary_search(read_blocks.begin(),
                               read_blocks.end(),
                               mapping.device_block_id)) {
          plan->direct_blocks.emplace_back(mapping.device_block_id);
        }
      }
      normalize_blocks(&plan->direct_blocks);
      if (!plan->direct_blocks.empty() &&
          !context->plan_direct_load(*direct, *plan)) {
        LOG(ERROR) << "Invalid Prefill direct Host restore plan, batch_id="
                   << batch_id;
        valid = false;
      }
    }

    context->local_valid_ = valid;
    if (valid) {
      if (kpool_tail_cold_template_.defined()) {
        std::lock_guard<std::mutex> tail_lock(kpool_tail_mutex_);
        context->cold_kpool_slots_ = linear_slots.cold_slots;
        const auto queue_resets = [&](const std::vector<int64_t>& slots) {
          for (int64_t slot : slots) {
            const uint64_t reset_batch_id =
                kpool_tail_reset_batch_ids_[static_cast<size_t>(slot)];
            if (reset_batch_id != 0 && reset_batch_id <= batch_id) {
              context->cold_kpool_slots_.emplace_back(slot);
            }
          }
        };
        queue_resets(linear_slots.read_slots);
        queue_resets(linear_slots.write_slots);
        normalize_blocks(&context->cold_kpool_slots_);
        context->kpool_tail_resets_.reserve(linear_slots.write_slots.size());
        // A restored read-only checkpoint still lacks a tail after this batch.
        // Acknowledge a reset only when this batch writes its replacement;
        // clear the pending flag at commit so an overlapped successor batch
        // does not redundantly wipe the replacement tail. cancel_preparation()
        // restores the flag if this batch is later cancelled.
        for (int64_t slot : linear_slots.write_slots) {
          uint64_t& reset_batch_id =
              kpool_tail_reset_batch_ids_[static_cast<size_t>(slot)];
          if (reset_batch_id != 0 && reset_batch_id <= batch_id) {
            context->kpool_tail_resets_.emplace_back(slot, reset_batch_id);
            reset_batch_id = 0;
          }
        }
        context->kpool_read_slots_.reserve(linear_slots.read_slots.size());
        std::set_difference(linear_slots.read_slots.begin(),
                            linear_slots.read_slots.end(),
                            context->cold_kpool_slots_.begin(),
                            context->cold_kpool_slots_.end(),
                            std::back_inserter(context->kpool_read_slots_));
      }

      context->read_blocks_ = std::move(read_blocks);
      context->write_blocks_ = std::move(write_blocks);
      context->read_linear_slots_ = std::move(linear_slots.read_slots);
      context->write_linear_slots_ = std::move(linear_slots.write_slots);
      context->host_read_write_overlap_ =
          host_pool_.shared() &&
          (blocks_intersect(context->read_blocks_, context->write_blocks_) ||
           blocks_intersect(context->kpool_read_slots_,
                            context->write_linear_slots_));

      // Snapshot slot fences and advance slot ownership atomically under
      // state_mutex_ so concurrent/back-to-back submits see strict FIFO order.
      context->saved_slot_fences_ = slot_fences_;
      context->saved_last_context_ = last_submitted_context_;
      if (!host_pool_.shared()) {
        auto write_it = in_flight_full_writers_.begin();
        while (write_it != in_flight_full_writers_.end()) {
          auto writer = write_it->lock();
          if (writer == nullptr ||
              writer->retired_.load(std::memory_order_acquire) ||
              writer->is_cancelled_or_aborted()) {
            write_it = in_flight_full_writers_.erase(write_it);
            continue;
          }
          if ((!context->read_blocks_.empty() &&
               blocks_intersect(context->read_blocks_,
                                writer->write_blocks_)) ||
              (!context->kpool_read_slots_.empty() &&
               blocks_intersect(context->kpool_read_slots_,
                                writer->write_linear_slots_))) {
            context->raw_prev_full_contexts_.emplace_back(std::move(writer));
          }
          ++write_it;
        }
      }
      if (linear_slot_count_ > 0) {
        auto write_it = in_flight_linear_writers_.begin();
        while (write_it != in_flight_linear_writers_.end()) {
          auto writer = write_it->lock();
          if (writer == nullptr ||
              writer->retired_.load(std::memory_order_acquire) ||
              writer->is_cancelled_or_aborted()) {
            write_it = in_flight_linear_writers_.erase(write_it);
            continue;
          }
          if (!context->read_linear_slots_.empty() &&
              blocks_intersect(context->read_linear_slots_,
                               writer->write_linear_slots_)) {
            context->raw_prev_linear_contexts_.emplace_back(std::move(writer));
          }
          ++write_it;
        }
      }
      for (size_t slot = 0; slot < slots_.size(); ++slot) {
        if (last_in_batch_owner[slot] >= 0) {
          slot_fences_[slot] = {context, last_in_batch_owner[slot]};
        }
      }
      next_full_slot_cursor_ = full_cursor;
      next_linear_slot_cursor_ = linear_cursor;
      last_submitted_context_ = context;
      context->committed_state_ = true;
      if (!host_pool_.shared() && (!context->write_blocks_.empty() ||
                                   !context->write_linear_slots_.empty())) {
        in_flight_full_writers_.emplace_back(context);
      }
      if (linear_slot_count_ > 0 && !context->write_linear_slots_.empty()) {
        in_flight_linear_writers_.emplace_back(context);
      }
      if (plan->layout != nullptr) {
        plan->buffer_pool_blocks.reserve(context->read_blocks_.size());
        std::set_difference(context->read_blocks_.begin(),
                            context->read_blocks_.end(),
                            plan->direct_blocks.begin(),
                            plan->direct_blocks.end(),
                            std::back_inserter(plan->buffer_pool_blocks));
      }
    }
    context->initial_plan_ = std::move(plan);
    in_flight_contexts_.erase(
        std::remove_if(
            in_flight_contexts_.begin(),
            in_flight_contexts_.end(),
            [](const std::weak_ptr<PrefillLayerwiseForwardContext>& weak) {
              return weak.expired();
            }),
        in_flight_contexts_.end());
    in_flight_contexts_.emplace_back(context);
    if (context->async_mode_) {
      std::lock_guard<std::mutex> lock(loader_mutex_);
      loader_queue_.emplace_back(context);
    }
  }

  if (context->async_mode_) {
    loader_cv_.notify_one();
  }
  return context;
}

bool PrefillLayerwiseKVCache::vote_preparation(
    uint64_t batch_id,
    bool local_prepared,
    ProcessGroup* preparation_group) const {
  if (preparation_group == nullptr || preparation_group->world_size() <= 1) {
    return local_prepared;
  }
  const torch::TensorOptions options =
      torch::dtype(torch::kInt64).device(device_);
  const torch::Tensor local_status =
      torch::full({1}, static_cast<int64_t>(local_prepared), options);
  const torch::Tensor rank_status =
      preparation_group->allgather_base_sync(local_status).to(torch::kCPU);
  // A malformed collective result cannot give a rank-uniform execution
  // decision; continuing would let some ranks enter model collectives alone.
  CHECK_EQ(rank_status.numel(), preparation_group->world_size())
      << "Invalid prefill KV preparation collective result.";
  const bool all_prepared = rank_status.eq(1).all().item<bool>();
  if (!all_prepared) {
    LOG(ERROR) << "Prefill KV preparation rejected across ranks, batch_id="
               << batch_id << ", rank=" << preparation_group->rank()
               << ", local_prepared=" << local_prepared;
  }
  return all_prepared;
}

bool PrefillLayerwiseKVCache::activate(
    const std::shared_ptr<PrefillLayerwiseForwardContext>& context,
    const Stream* compute_stream,
    ProcessGroup* preparation_group) {
  CHECK(context != nullptr && context->owner_ == this);
  auto cancel = folly::makeGuard([&context]() {
    if (context != nullptr) {
      context->cancel_preparation();
    }
  });
  const bool stream_valid = device_.is_cpu() || compute_stream != nullptr;
  if (!stream_valid) {
    LOG(ERROR) << "Prefill layerwise KV activate requires non-null compute "
                  "stream on device, batch_id="
               << context->batch_id_;
  }
  context->compute_stream_ = compute_stream;

  bool local_prepared = false;
  if (context->async_mode_) {
    const bool entered_ok =
        wait_for_copy(context->enter_ready_, /*layer_index=*/-1, "enter");
    const bool l0_ok =
        entered_ok &&
        wait_for_copy(context->load_ready_.front(), /*layer_index=*/0, "H2D");
    local_prepared = stream_valid && entered_ok && l0_ok && !failed_ &&
                     !context->is_cancelled_or_aborted();
  } else {
    bool valid = context->local_valid_ && stream_valid && !failed_;
    if (host_pool_.shared()) {
      const auto enter_result = host_pool_.enter(context->batch_id_,
                                                 context->read_blocks_,
                                                 context->write_blocks_,
                                                 context->read_linear_slots_,
                                                 context->write_linear_slots_,
                                                 valid);
      context->set_accepted_seq(enter_result.accepted_seq);
      valid = enter_result.accepted && valid;
    }
    if (valid) {
      auto& plan = *context->initial_plan_;
      resolve_restore_dependencies(*context, &plan);
      const uint64_t accepted_seq = context->accepted_seq();
      const bool use_background_direct =
          (!context->read_blocks_.empty() ||
           !context->read_linear_slots_.empty()) &&
          plan.layout != nullptr && copy_workers_ != nullptr;
      const int64_t layers = static_cast<int64_t>(size());
      for (int64_t layer = 0; layer < layers; ++layer) {
        const size_t idx = static_cast<size_t>(layer);
        if (context->prev_in_batch_[idx] >= 0) {
          continue;
        }
        const int32_t slot = context->layer_slots_[idx];
        const auto& fence =
            context->saved_slot_fences_[static_cast<size_t>(slot)];
        if (fence.ctx != nullptr &&
            !fence.ctx->wait_layer_released(fence.layer, context.get())) {
          valid = false;
          break;
        }
        const bool is_linear = layout_.layer_is_linear[idx] != 0;
        if (is_linear) {
          if (!context->read_linear_slots_.empty()) {
            for (const auto& prev_writer : context->raw_prev_linear_contexts_) {
              if (!prev_writer->wait_layer_save(layer, context.get())) {
                valid = false;
                break;
              }
            }
            if (!valid) {
              break;
            }
          }
        } else {
          const std::vector<int64_t>& pool_blocks =
              plan.layout != nullptr ? plan.buffer_pool_blocks
                                     : context->read_blocks_;
          const bool reads_host_pool =
              !pool_blocks.empty() || !context->kpool_read_slots_.empty();
          if (reads_host_pool) {
            if (host_pool_.shared()) {
              if (accepted_seq > 1 &&
                  !host_pool_.wait_write_ready(
                      accepted_seq - 1, layer, &context->cancel_or_abort_)) {
                valid = false;
                break;
              }
            } else {
              for (const auto& prev_writer : context->raw_prev_full_contexts_) {
                if (!prev_writer->wait_layer_save(layer, context.get())) {
                  valid = false;
                  break;
                }
              }
              if (!valid) {
                break;
              }
            }
          }
        }
        if (use_background_direct) {
          std::shared_ptr<
              const PrefillLayerwiseForwardContext::InitialHostLoadPlan>
              background_plan = context->initial_plan_;
          auto self = context;
          context->load_ready_[idx] = schedule_copy(
              *copy_workers_,
              kDirectRestoreWorker,
              [self = std::move(self),
               background_plan = std::move(background_plan),
               layer] {
                return self->load_initial_layer(layer, *background_plan);
              });
        } else if (!context->load_initial_layer(layer, plan)) {
          valid = false;
          break;
        }
      }
      if (valid && !wait_for_copy(context->load_ready_.front(),
                                  /*layer_index=*/0,
                                  "H2D")) {
        valid = false;
      }
      if (valid) {
        // Vote on failures already visible before forward. Pending copies
        // still overlap with early-layer compute and are checked before use.
        for (size_t layer = 1; layer < context->load_ready_.size(); ++layer) {
          const auto& ready = context->load_ready_[layer];
          if (ready.valid() &&
              ready.wait_for(std::chrono::seconds(0)) ==
                  std::future_status::ready &&
              !ready.get()) {
            valid = false;
            break;
          }
        }
      }
    }
    local_prepared = valid && !failed_;
  }

  if (!vote_preparation(
          context->batch_id_, local_prepared, preparation_group)) {
    return false;
  }
  context->prepare_kpool_tail_cold_tensors();
  context->active_ = true;
  cancel.dismiss();
  return true;
}

std::shared_ptr<PrefillLayerwiseForwardContext> PrefillLayerwiseKVCache::submit(
    const ModelInputParams& params,
    int64_t block_size,
    const Stream* compute_stream,
    bool expect_push) {
  const bool stream_valid = device_.is_cpu() || compute_stream != nullptr;
  auto context = extract_and_enqueue(params,
                                     block_size,
                                     expect_push,
                                     /*allow_sync_restore=*/true,
                                     stream_valid);
  if (!activate(context, compute_stream, /*preparation_group=*/nullptr)) {
    return nullptr;
  }
  return context;
}

std::optional<std::shared_ptr<PrefillLayerwiseForwardContext>>
PrefillLayerwiseKVCache::submit(const ModelInputParams& params,
                                int64_t block_size,
                                const Stream* compute_stream,
                                bool expect_push,
                                ProcessGroup* preparation_group,
                                bool empty_shard) {
  if (empty_shard) {
    const bool prepared =
        params.meta.batch_forward_type.no_decode() && !expect_push &&
        !params.has_host_restore() &&
        params.parallel.host_backed_restore == nullptr &&
        !params.parallel.host_restore_rejected &&
        params.parallel.layer_wise_load_synchronizer == nullptr &&
        params.block_copy.swap_blocks.empty();
    if (!vote_preparation(params.meta.batch_id, prepared, preparation_group)) {
      return std::nullopt;
    }
    return std::shared_ptr<PrefillLayerwiseForwardContext>{};
  }
  const bool stream_valid = device_.is_cpu() || compute_stream != nullptr;
  auto context = extract_and_enqueue(params,
                                     block_size,
                                     expect_push,
                                     /*allow_sync_restore=*/true,
                                     stream_valid);
  if (!activate(context, compute_stream, preparation_group)) {
    return std::nullopt;
  }
  return context;
}

std::shared_ptr<PrefillLayerwiseForwardContext> PrefillLayerwiseKVCache::submit(
    std::vector<int64_t> read_blocks,
    std::vector<int64_t> write_blocks,
    const Stream* compute_stream,
    bool expect_push) {
  const bool stream_valid = device_.is_cpu() || compute_stream != nullptr;
  auto context = enqueue_async(std::move(read_blocks),
                               std::move(write_blocks),
                               {},
                               expect_push,
                               /*params=*/nullptr,
                               /*metadata_valid=*/stream_valid);
  if (!activate(context, compute_stream, /*preparation_group=*/nullptr)) {
    return nullptr;
  }
  return context;
}

bool PrefillLayerwiseKVCache::begin(std::vector<int64_t> read_blocks,
                                    std::vector<int64_t> write_blocks,
                                    const Stream* compute_stream,
                                    bool expect_push) {
  auto context = submit(std::move(read_blocks),
                        std::move(write_blocks),
                        compute_stream,
                        expect_push);
  if (context == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> lock(active_context_mutex_);
  active_context_ = std::move(context);
  return true;
}

bool PrefillLayerwiseKVCache::begin(const ModelInputParams& params,
                                    int64_t block_size,
                                    const Stream* compute_stream,
                                    bool expect_push) {
  auto context = submit(params, block_size, compute_stream, expect_push);
  if (context == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> lock(active_context_mutex_);
  active_context_ = std::move(context);
  return true;
}

bool PrefillLayerwiseKVCache::begin(const ModelInputParams& params,
                                    int64_t block_size,
                                    const Stream* compute_stream,
                                    bool expect_push,
                                    ProcessGroup* preparation_group,
                                    bool empty_shard) {
  auto submitted = submit(params,
                          block_size,
                          compute_stream,
                          expect_push,
                          preparation_group,
                          empty_shard);
  if (!submitted.has_value()) {
    return false;
  }
  if (*submitted != nullptr) {
    std::lock_guard<std::mutex> lock(active_context_mutex_);
    active_context_ = std::move(*submitted);
  }
  return true;
}

void PrefillLayerwiseKVCache::notify_push_completion(
    std::optional<int64_t> layer,
    bool safe_to_reuse) {
  std::shared_ptr<PrefillLayerwiseForwardContext> ctx;
  {
    std::lock_guard<std::mutex> lock(active_context_mutex_);
    ctx = active_context_;
  }
  if (ctx != nullptr) {
    ctx->notify_push_completion(layer, safe_to_reuse);
  }
}

bool PrefillLayerwiseKVCache::synchronize_layer(int64_t layer_index) {
  std::shared_ptr<PrefillLayerwiseForwardContext> ctx;
  {
    std::lock_guard<std::mutex> lock(active_context_mutex_);
    ctx = active_context_;
  }
  return ctx != nullptr && ctx->synchronize_layer(layer_index);
}

bool PrefillLayerwiseKVCache::finish() {
  std::shared_ptr<PrefillLayerwiseForwardContext> ctx;
  {
    std::lock_guard<std::mutex> lock(active_context_mutex_);
    ctx = active_context_;
  }
  if (ctx == nullptr) {
    abort();
    return false;
  }
  const bool finished = ctx->finish();
  {
    std::lock_guard<std::mutex> lock(active_context_mutex_);
    if (active_context_ == ctx) {
      active_context_.reset();
    }
  }
  return finished;
}

void PrefillLayerwiseKVCache::abort() {
  failed_ = true;
  host_pool_.fail();
  sync_cv_.notify_all();
  loader_cv_.notify_all();

  std::vector<std::shared_ptr<PrefillLayerwiseForwardContext>> contexts;
  {
    std::lock_guard<std::mutex> lock(active_context_mutex_);
    if (active_context_ != nullptr) {
      contexts.emplace_back(std::move(active_context_));
    }
  }
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    for (const auto& weak : in_flight_contexts_) {
      if (auto ctx = weak.lock()) {
        contexts.emplace_back(std::move(ctx));
      }
    }
    in_flight_contexts_.clear();
  }
  for (const auto& ctx : contexts) {
    ctx->abort();
  }
}

bool PrefillLayerwiseKVCache::record_stream(int64_t /*layer_index*/,
                                            Stream* /*stream*/) {
  LOG(ERROR) << "Prefill layerwise KV cache is a load synchronizer, not an "
                "event recorder.";
  return false;
}

PrefillLayerwiseForwardContext::PrefillLayerwiseForwardContext(
    PrefillLayerwiseKVCache* owner,
    int32_t start_full_cursor,
    int32_t start_linear_cursor,
    std::vector<int32_t> layer_slots,
    std::vector<int64_t> prev_in_batch,
    bool async_mode)
    : owner_(owner),
      start_full_cursor_(start_full_cursor),
      start_linear_cursor_(start_linear_cursor),
      async_mode_(async_mode),
      layer_slots_(std::move(layer_slots)),
      prev_in_batch_(std::move(prev_in_batch)),
      next_in_batch_(owner->size(), -1),
      load_ready_(owner->size()),
      save_ready_(owner->size()),
      save_done_(owner->size(), 0),
      save_ok_(owner->size(), 0),
      push_completed_layers_(owner->size(), 0) {
  for (size_t layer = 0; layer < prev_in_batch_.size(); ++layer) {
    const int64_t previous = prev_in_batch_[layer];
    if (previous >= 0) {
      next_in_batch_[static_cast<size_t>(previous)] =
          static_cast<int64_t>(layer);
    }
  }
  if (!async_mode_) {
    pending_sync_load_layers_.reserve(owner_->slots_.size());
  } else {
    enter_ready_ = enter_promise_.get_future().share();
    const size_t layers = owner->size();
    load_promises_.resize(layers);
    load_fulfilled_.assign(layers, 0);
    for (size_t layer = 0; layer < layers; ++layer) {
      load_ready_[layer] = load_promises_[layer].get_future().share();
    }
  }
}

PrefillLayerwiseForwardContext::~PrefillLayerwiseForwardContext() {
  if (!retired_.load(std::memory_order_acquire)) {
    abort();
  }
}

const std::vector<KVCache>& PrefillLayerwiseForwardContext::slot_caches()
    const {
  return owner_->slot_caches();
}

uint32_t PrefillLayerwiseForwardContext::size() const { return owner_->size(); }

uint64_t PrefillLayerwiseForwardContext::accepted_seq() const {
  std::lock_guard<std::mutex> lock(owner_->sync_mutex_);
  return accepted_seq_;
}

void PrefillLayerwiseForwardContext::set_accepted_seq(uint64_t seq) {
  std::lock_guard<std::mutex> lock(owner_->sync_mutex_);
  accepted_seq_ = seq;
}

void PrefillLayerwiseForwardContext::fulfill_enter(bool value) {
  if (!async_mode_ || enter_fulfilled_) {
    return;
  }
  enter_fulfilled_ = true;
  enter_promise_.set_value(value);
}

void PrefillLayerwiseForwardContext::fulfill_load(int64_t layer_index,
                                                  bool value) {
  if (!async_mode_) {
    return;
  }
  const size_t index = static_cast<size_t>(layer_index);
  if (!load_fulfilled_[index]) {
    load_fulfilled_[index] = 1;
    load_promises_[index].set_value(value);
  }
}

void PrefillLayerwiseForwardContext::fulfill_remaining_loads(int64_t from_layer,
                                                             bool value) {
  if (!async_mode_) {
    return;
  }
  fulfill_enter(value);
  for (int64_t layer = from_layer; layer < static_cast<int64_t>(size());
       ++layer) {
    fulfill_load(layer, value);
  }
}

void PrefillLayerwiseForwardContext::release_restore_wait() {
  owner_->host_pool_.wait_for_restore_completion(restore_batch_id_);
  owner_->host_pool_.wait_for_local_linear_restore_completion(
      restore_batch_id_);
  restore_batch_id_ = 0;
}

bool PrefillLayerwiseForwardContext::layer_restore_ready(int64_t layer_index,
                                                         bool wait) const {
  if (owner_->layout_.layer_is_linear[static_cast<size_t>(layer_index)] != 0) {
    return owner_->host_pool_.local_linear_restore_ready(
        read_linear_restore_dependency_, layer_index, wait, &cancel_or_abort_);
  }
  return owner_->host_pool_.restore_ready(
      read_restore_dependency_, layer_index, wait, &cancel_or_abort_);
}

bool PrefillLayerwiseForwardContext::load_initial_layer(
    int64_t layer_index,
    const InitialHostLoadPlan& plan) {
  if (owner_->layout_.layer_is_linear[static_cast<size_t>(layer_index)] != 0) {
    return read_linear_slots_.empty() ||
           (layer_restore_ready(layer_index, /*wait=*/true) &&
            copy_layer(layer_index, /*load=*/true, {}, read_linear_slots_, {}));
  }
  const bool direct = plan.layout != nullptr && !plan.direct_blocks.empty();
  if (direct && !copy_layer(layer_index,
                            /*load=*/true,
                            plan.direct_blocks,
                            {},
                            {},
                            &plan)) {
    return false;
  }
  const auto& pool_blocks = direct ? plan.buffer_pool_blocks : read_blocks_;
  if (!pool_blocks.empty() &&
      !owner_->host_pool_.restore_ready(plan.buffer_pool_dependency,
                                        layer_index,
                                        /*wait=*/true,
                                        &cancel_or_abort_)) {
    return false;
  }
  if (pool_blocks.empty() && kpool_read_slots_.empty()) {
    return true;
  }
  return copy_layer(
      layer_index, /*load=*/true, pool_blocks, {}, kpool_read_slots_);
}

bool PrefillLayerwiseForwardContext::plan_direct_load(
    const HostBackedKVRestore& direct,
    InitialHostLoadPlan& plan) const {
  if (direct.layout == nullptr) {
    return false;
  }
  plan.layout = direct.layout;
  plan.direct_layers.resize(size());
  const auto& groups = plan.layout->groups();
  plan.block_sources.resize(groups.size());
  // Use the first KV group covering each initial shared layer. Retain its
  // mapping once for all initial layers that source from it.
  for (size_t group_index = 0; group_index < groups.size(); ++group_index) {
    const HostKVGroupLayout& group = groups[group_index];
    if (!is_group_block_type(group, BlockType::KV)) {
      continue;
    }
    auto& sources = plan.block_sources[group_index];
    for (const HostKVLayerLayout& source : group.layers) {
      if (source.block_type != BlockType::KV) {
        continue;
      }
      const int64_t layer = source.absolute_layer_id;
      if (layer < 0 || layer >= static_cast<int64_t>(size())) {
        continue;
      }
      const size_t idx = static_cast<size_t>(layer);
      if (owner_->layout_.layer_is_linear[idx] != 0 ||
          prev_in_batch_[idx] >= 0) {
        continue;
      }
      if (plan.direct_layers[idx].slot >= 0) {
        continue;
      }
      if (sources.empty() &&
          !match_direct_blocks(
              group, direct.mappings, plan.direct_blocks, sources)) {
        return false;
      }
      const int32_t slot = layer_slots_[idx];
      for (const KVCacheTensor& entry :
           owner_->layer_cache_for_slot(layer, slot).get_cache_tensors()) {
        if (entry.group_id != cache_group_id(BlockType::KV)) {
          continue;
        }
        const auto host = group.host_roles.find(entry.role);
        const auto device = source.device_roles.find(entry.role);
        if (host == group.host_roles.end() ||
            device == source.device_roles.end() ||
            host->second.scalar_type() != entry.tensor.scalar_type() ||
            device->second.size(0) != owner_->block_count_ ||
            device->second.nbytes() != entry.tensor.nbytes()) {
          return false;
        }
      }
      plan.direct_layers[idx] = {source.group_layer_slot, group_index};
    }
  }
  for (int64_t layer = 0; layer < static_cast<int64_t>(size()); ++layer) {
    const size_t idx = static_cast<size_t>(layer);
    if (owner_->layout_.layer_is_linear[idx] == 0 && prev_in_batch_[idx] < 0 &&
        plan.direct_layers[idx].slot < 0) {
      return false;
    }
  }
  return true;
}

void PrefillLayerwiseForwardContext::prepare_kpool_tail_cold_tensors() {
  if (cold_kpool_slots_.empty() ||
      !owner_->kpool_tail_cold_template_.defined()) {
    cold_kpool_tail_indices_ = torch::Tensor();
    cold_kpool_tail_values_ = torch::Tensor();
    return;
  }
  const torch::Tensor host_indices =
      torch::tensor(cold_kpool_slots_, torch::dtype(torch::kInt64));
  const int64_t cold_count = host_indices.size(0);
  std::lock_guard<std::mutex> tail_lock(owner_->kpool_tail_mutex_);
  run_on_stream(compute_stream_, [&]() {
    cold_kpool_tail_indices_ = owner_->device_.is_cpu()
                                   ? host_indices
                                   : host_indices.to(owner_->device_);
    if (owner_->kpool_tail_cold_template_.size(0) < cold_count) {
      owner_->kpool_tail_cold_template_ =
          owner_->kpool_tail_cold_template_.narrow(0, 0, 1)
              .repeat({cold_count, 1, 1, 1})
              .contiguous();
    }
    cold_kpool_tail_values_ =
        owner_->kpool_tail_cold_template_.narrow(0, 0, cold_count);
  });
}

void PrefillLayerwiseForwardContext::reset_kpool_tail_cold_slots(
    int64_t layer_index) const {
  if (owner_->layout_.layer_is_linear[static_cast<size_t>(layer_index)] != 0 ||
      !cold_kpool_tail_indices_.defined()) {
    return;
  }
  torch::Tensor kpool_tail =
      owner_->layer_cache(*this, layer_index).get_kpool_tail();
  if (!kpool_tail.defined()) {
    return;
  }
  run_on_stream(compute_stream_, [&]() {
    kpool_tail.index_copy_(
        0, cold_kpool_tail_indices_, cold_kpool_tail_values_);
  });
}

bool PrefillLayerwiseForwardContext::synchronize_layer(int64_t layer_index) {
  if (!active_ || owner_->failed_ || layer_index != current_layer_ + 1 ||
      layer_index >= static_cast<int64_t>(size())) {
    LOG(ERROR) << "Out-of-order prefill KV layer: requested=" << layer_index
               << ", current=" << current_layer_;
    return false;
  }
  if (current_layer_ >= 0) {
    if (!save_layer(current_layer_)) {
      abort();
      return false;
    }
    if (!async_mode_) {
      const int64_t next = next_in_batch_[static_cast<size_t>(current_layer_)];
      if (next >= 0) {
        const auto position =
            std::lower_bound(pending_sync_load_layers_.begin(),
                             pending_sync_load_layers_.end(),
                             next);
        pending_sync_load_layers_.insert(position, next);
      }
    }
  }
  if (!async_mode_) {
    // Sync CPU fallback: keep model-layer order for H2D submission and retry
    // blocked future layers without blocking other physical slots.
    for (auto it = pending_sync_load_layers_.begin();
         it != pending_sync_load_layers_.end();) {
      const int64_t candidate = *it;
      const int64_t previous = prev_in_batch_[static_cast<size_t>(candidate)];
      if (candidate > layer_index &&
          (!push_layer_complete(previous) ||
           !layer_restore_ready(candidate, /*wait=*/false))) {
        ++it;
        continue;
      }
      if (!load_layer(candidate)) {
        abort();
        return false;
      }
      it = pending_sync_load_layers_.erase(it);
    }
  }
  if (!wait_for_copy(
          load_ready_[static_cast<size_t>(layer_index)], layer_index, "H2D")) {
    // Peers may already be entering this layer's collectives. Invalidate the
    // shared pool and wake its waiters before stopping this worker.
    owner_->host_pool_.fail();
    LOG(FATAL)
        << "Prefill KV load failed after the rank-wide preparation vote, layer="
        << layer_index;
  }
  reset_kpool_tail_cold_slots(layer_index);
  current_layer_ = layer_index;
  return true;
}

bool PrefillLayerwiseForwardContext::copy_layer(
    int64_t layer_index,
    bool load,
    const std::vector<int64_t>& blocks,
    const std::vector<int64_t>& linear_slots,
    const std::vector<int64_t>& kpool_slots,
    const InitialHostLoadPlan* direct) {
  const int32_t slot = layer_slots_[static_cast<size_t>(layer_index)];
  const std::vector<KVCacheTensor> device =
      owner_->layer_cache_for_slot(layer_index, slot).get_cache_tensors();
  const std::vector<KVCacheTensor> host =
      direct == nullptr
          ? owner_->host_caches()[static_cast<size_t>(layer_index)]
                .get_cache_tensors()
          : std::vector<KVCacheTensor>{};
  const auto fold_rows = [this](const torch::Tensor& tensor,
                                KVCacheTensorRole::Value role) {
    if (role == KVCacheTensorRole::SSM && owner_->ssm_checkpoint_stride_ > 1) {
      std::vector<int64_t> folded = tensor.sizes().vec();
      CHECK_GT(folded.size(), 0u);
      CHECK_EQ(folded[0],
               owner_->linear_slot_count_ * owner_->ssm_checkpoint_stride_);
      folded[0] = owner_->linear_slot_count_;
      folded.insert(folded.begin() + 1, owner_->ssm_checkpoint_stride_);
      return tensor.view(folded);
    }
    if (owner_->kv_split_size_ > 1 && role != KVCacheTensorRole::CONV &&
        role != KVCacheTensorRole::SSM &&
        role != KVCacheTensorRole::KPOOL_TAIL) {
      return fold_tensor_rows_for_transfer(
          tensor, role, /*replicated_block_pages=*/1);
    }
    return tensor;
  };
  std::vector<torch::Tensor> sources;
  std::vector<torch::Tensor> destinations;
  const size_t direct_hint =
      direct == nullptr ? 0
                        : device.size() * (blocks.size() + linear_slots.size() +
                                           kpool_slots.size());
  sources.reserve(direct != nullptr ? direct_hint : device.size() * 4);
  destinations.reserve(direct != nullptr ? direct_hint : device.size() * 4);
  const InitialHostLoadPlan::DirectLayer* source_layer =
      direct == nullptr
          ? nullptr
          : &direct->direct_layers[static_cast<size_t>(layer_index)];
  const HostKVGroupLayout* source_group =
      source_layer == nullptr
          ? nullptr
          : &direct->layout->groups()[source_layer->group_index];
  for (size_t role = 0; role < device.size(); ++role) {
    const KVCacheTensorRole::Value tensor_role = device[role].role;
    const bool is_kv_group =
        device[role].group_id == cache_group_id(BlockType::KV);
    if (source_group != nullptr) {
      if (!is_kv_group) {
        continue;
      }
      const torch::Tensor device_rows =
          fold_rows(device[role].tensor, tensor_role);
      const torch::Tensor& source = source_group->host_roles.at(tensor_role);
      const auto& regions = source_group->role_block_regions.at(tensor_role);
      const size_t element_size = source.element_size();
      const size_t host_row_bytes = source[0][source_layer->slot].nbytes();
      const size_t device_row_bytes = device_rows[0].nbytes();
      const bool full_block =
          regions.size() == 1 && regions.front().host_offset == 0 &&
          regions.front().device_offset == 0 && regions.front().rows == 1 &&
          regions.front().bytes == host_row_bytes &&
          host_row_bytes == device_row_bytes;
      for (const auto& [block, source_block] :
           direct->block_sources[source_layer->group_index]) {
        torch::Tensor source_row = source[source_block][source_layer->slot];
        torch::Tensor destination_row = device_rows[block];
        if (full_block) {
          sources.emplace_back(std::move(source_row));
          destinations.emplace_back(std::move(destination_row));
          continue;
        }
        source_row = source_row.view({-1});
        destination_row = destination_row.view({-1});
        for (const HostCacheCopyRegion& region : regions) {
          const bool contiguous = region.host_stride == region.bytes;
          const size_t rows = contiguous ? 1 : region.rows;
          const int64_t elements = static_cast<int64_t>(
              region.bytes / element_size * (contiguous ? region.rows : 1));
          for (size_t row = 0; row < rows; ++row) {
            const int64_t source_offset = static_cast<int64_t>(
                (region.host_offset + row * region.host_stride) / element_size);
            const int64_t destination_offset = static_cast<int64_t>(
                (region.device_offset + row * region.bytes) / element_size);
            sources.emplace_back(source_row.narrow(0, source_offset, elements));
            destinations.emplace_back(
                destination_row.narrow(0, destination_offset, elements));
          }
        }
      }
      continue;
    }
    const std::vector<int64_t>* indices = nullptr;
    if (is_kv_group) {
      indices = &blocks;
    } else if (tensor_role == KVCacheTensorRole::KPOOL_TAIL) {
      indices = &kpool_slots;
    } else {
      indices = &linear_slots;
    }
    if (indices->empty()) {
      continue;
    }
    const torch::Tensor device_rows =
        fold_rows(device[role].tensor, tensor_role);
    const torch::Tensor host_rows = fold_rows(host[role].tensor, tensor_role);
    const torch::Tensor& src_rows = load ? host_rows : device_rows;
    const torch::Tensor& dst_rows = load ? device_rows : host_rows;
    if (src_rows.is_contiguous() && dst_rows.is_contiguous()) {
      // `indices` is sorted and deduplicated, so contiguous runs map directly
      // to single dim-0 slices on both Host and Device, reducing Tensor view
      // overhead and DMA descriptor fragmentation.
      for (size_t start = 0; start < indices->size();) {
        size_t end = start + 1;
        while (end < indices->size() &&
               (*indices)[end] == (*indices)[end - 1] + 1) {
          ++end;
        }
        const int64_t first = (*indices)[start];
        const int64_t count = static_cast<int64_t>(end - start);
        sources.emplace_back(src_rows.narrow(/*dim=*/0, first, count));
        destinations.emplace_back(dst_rows.narrow(/*dim=*/0, first, count));
        start = end;
      }
    } else {
      for (int64_t idx : *indices) {
        sources.emplace_back(src_rows[idx]);
        destinations.emplace_back(dst_rows[idx]);
      }
    }
  }
  if (sources.empty()) {
    return true;
  }
  if (owner_->batch_memcpy_ == nullptr) {
    for (size_t index = 0; index < sources.size(); ++index) {
      destinations[index].copy_(sources[index]);
    }
    return true;
  }
  const bool success =
      load ? owner_->batch_memcpy_->submit_h2d(
                 sources, destinations, owner_->load_stream_.get())
           : owner_->batch_memcpy_->copy_d2h(
                 sources, destinations, owner_->save_stream_.get());
  // A partially completed writeback can corrupt authoritative Host data.
  if (!success && !load) {
    owner_->host_pool_.fail();
    LOG(FATAL) << "Prefill KV Host writeback failed, layer=" << layer_index;
  }
  if (!success) {
    LOG(ERROR) << "Prefill KV copy failed: layer=" << layer_index
               << ", direction=" << (load ? "H2D" : "D2H")
               << ", blocks=" << blocks.size()
               << ", linear_slots=" << linear_slots.size()
               << ", kpool_slots=" << kpool_slots.size();
  }
  return success;
}

bool PrefillLayerwiseForwardContext::load_layer(int64_t layer_index) {
  const size_t idx = static_cast<size_t>(layer_index);
  const int64_t previous_layer = prev_in_batch_[idx];
  CHECK_GE(previous_layer, 0);
  if (!wait_layer_released(previous_layer, this)) {
    return false;
  }
  const bool is_linear = owner_->layout_.layer_is_linear[idx] != 0;
  if (is_linear) {
    if (!read_linear_slots_.empty()) {
      for (const auto& prev_writer : raw_prev_linear_contexts_) {
        if (!prev_writer->wait_layer_save(layer_index, this)) {
          return false;
        }
      }
    }
    return read_linear_slots_.empty() ||
           (layer_restore_ready(layer_index, /*wait=*/true) &&
            copy_layer(layer_index, /*load=*/true, {}, read_linear_slots_, {}));
  }
  const bool reads_host_pool =
      !read_blocks_.empty() || !kpool_read_slots_.empty();
  if (reads_host_pool) {
    if (owner_->host_pool_.shared()) {
      const uint64_t seq = accepted_seq();
      if (seq > 1 && !owner_->host_pool_.wait_write_ready(
                         seq - 1, layer_index, &cancel_or_abort_)) {
        return false;
      }
    } else {
      for (const auto& prev_writer : raw_prev_full_contexts_) {
        if (!prev_writer->wait_layer_save(layer_index, this)) {
          return false;
        }
      }
    }
  }
  if (!read_blocks_.empty() &&
      !layer_restore_ready(layer_index, /*wait=*/true)) {
    return false;
  }
  if (!reads_host_pool) {
    return true;
  }
  return copy_layer(
      layer_index, /*load=*/true, read_blocks_, {}, kpool_read_slots_);
}

bool PrefillLayerwiseForwardContext::save_layer(int64_t layer_index) {
  if (!async_mode_) {
    const bool ok = save_layer_to_host(layer_index, /*computed=*/nullptr);
    {
      std::lock_guard<std::mutex> lock(owner_->sync_mutex_);
      save_done_[static_cast<size_t>(layer_index)] = 1;
      save_ok_[static_cast<size_t>(layer_index)] = ok ? 1 : 0;
    }
    owner_->sync_cv_.notify_all();
    return ok;
  }
  StreamEventPtr computed;
  if (compute_stream_ != nullptr) {
    computed = compute_stream_->record_event();
    if (computed == nullptr) {
      return false;
    }
  }
  auto self = shared_from_this();
  std::shared_future<bool> future = schedule_copy(
      *owner_->copy_workers_,
      kSaveWorker,
      [self = std::move(self), layer_index, computed = std::move(computed)] {
        const bool ok = self->save_layer_to_host(layer_index, computed);
        {
          std::lock_guard<std::mutex> lock(self->owner_->sync_mutex_);
          self->save_done_[static_cast<size_t>(layer_index)] = 1;
          self->save_ok_[static_cast<size_t>(layer_index)] = ok ? 1 : 0;
        }
        self->owner_->sync_cv_.notify_all();
        return ok;
      });
  {
    std::lock_guard<std::mutex> lock(owner_->sync_mutex_);
    save_ready_[static_cast<size_t>(layer_index)] = std::move(future);
  }
  owner_->sync_cv_.notify_all();
  return true;
}

bool PrefillLayerwiseForwardContext::save_layer_to_host(
    int64_t layer_index,
    const StreamEventPtr& computed) {
  const bool is_linear =
      owner_->layout_.layer_is_linear[static_cast<size_t>(layer_index)] != 0;
  const uint64_t seq = accepted_seq();
  // An H2D future completes after DMA, and each rank waits for it before
  // running the layer. All ranks acknowledge that read before shared Host
  // writeback on non-linear layers; linear layers use rank-private mirrors.
  if (!is_linear && owner_->host_pool_.shared() && seq > 0) {
    if (!owner_->host_pool_.mark_read_complete(
            seq, layer_index, host_read_write_overlap_)) {
      return false;
    }
  }
#if defined(USE_NPU)
  if (computed != nullptr) {
    CHECK(computed->synchronize(kCopyStreamTimeoutMs))
        << "Cannot confirm Prefill KV compute completion, layer="
        << layer_index;
  }
#else
  CHECK(computed == nullptr);
#endif
  if (owner_->host_pool_.is_writer(layer_index)) {
    if (is_linear) {
      return owner_->host_pool_.local_linear_restore_ready(
                 write_linear_restore_dependency_,
                 layer_index,
                 /*wait=*/true) &&
             copy_layer(
                 layer_index, /*load=*/false, {}, write_linear_slots_, {});
    }
    const bool ok = owner_->host_pool_.restore_ready(write_restore_dependency_,
                                                     layer_index,
                                                     /*wait=*/true) &&
                    copy_layer(layer_index,
                               /*load=*/false,
                               write_blocks_,
                               {},
                               write_linear_slots_);
    if (!ok) {
      return false;
    }
    if (owner_->host_pool_.shared() && seq > 0) {
      owner_->host_pool_.mark_write_complete(seq, layer_index);
    }
    return true;
  }
  return true;
}

void PrefillLayerwiseForwardContext::cancel_preparation() {
  if (retired_.load(std::memory_order_acquire)) {
    return;
  }
  // No model or PUSH has started, so only scratch loads need draining. This
  // is distinct from execution abort: authoritative Host data is intact.
  cancel_or_abort_.store(true, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(owner_->sync_mutex_);
    cancelled_ = true;
    expect_push_ = false;
    push_finished_ = true;
    std::fill(push_completed_layers_.begin(), push_completed_layers_.end(), 0);
  }
  owner_->sync_cv_.notify_all();
  owner_->host_pool_.notify_all();

  // In shared HostPool mode, keep queued entries so loader_loop still
  // participates in host_pool_.enter() with valid=false and preserves the
  // cross-rank cohort barrier and next_cohort_seq_ alignment.
  if (async_mode_ && !owner_->host_pool_.shared()) {
    bool removed_from_queue = false;
    {
      std::lock_guard<std::mutex> lock(owner_->loader_mutex_);
      if (!loader_started_) {
        auto it = std::find_if(
            owner_->loader_queue_.begin(),
            owner_->loader_queue_.end(),
            [this](const std::shared_ptr<PrefillLayerwiseForwardContext>& ctx) {
              return ctx.get() == this;
            });
        if (it != owner_->loader_queue_.end()) {
          owner_->loader_queue_.erase(it);
          removed_from_queue = true;
        }
      }
    }
    if (removed_from_queue) {
      fulfill_remaining_loads(0, false);
    }
  }

  static_cast<void>(drain());

  uint64_t seq_to_skip = 0;
  {
    std::lock_guard<std::mutex> lock(owner_->sync_mutex_);
    seq_to_skip = accepted_seq_;
    accepted_seq_ = 0;
  }
  if (seq_to_skip > 0 && owner_->host_pool_.shared()) {
    owner_->host_pool_.skip_accepted_batch(seq_to_skip);
  }

  if (!kpool_tail_resets_.empty()) {
    std::lock_guard<std::mutex> tail_lock(owner_->kpool_tail_mutex_);
    for (const auto& [slot, reset_batch_id] : kpool_tail_resets_) {
      uint64_t& current =
          owner_->kpool_tail_reset_batch_ids_[static_cast<size_t>(slot)];
      current = std::max(current, reset_batch_id);
    }
    kpool_tail_resets_.clear();
  }

  bool rolled_back_fences = false;
  if (committed_state_) {
    std::lock_guard<std::mutex> state_lock(owner_->state_mutex_);
    if (owner_->last_submitted_context_.lock().get() == this) {
      owner_->next_full_slot_cursor_ = start_full_cursor_;
      owner_->next_linear_slot_cursor_ = start_linear_cursor_;
      owner_->slot_fences_ = saved_slot_fences_;
      owner_->last_submitted_context_ = saved_last_context_;
      rolled_back_fences = true;
    }
    committed_state_ = false;
  }

  std::vector<SlotFence> fences_to_release;
  std::vector<std::shared_ptr<PrefillLayerwiseForwardContext>>
      raw_full_to_release;
  std::vector<std::shared_ptr<PrefillLayerwiseForwardContext>>
      raw_linear_to_release;
  {
    std::lock_guard<std::mutex> lock(owner_->sync_mutex_);
    raw_full_to_release.swap(raw_prev_full_contexts_);
    raw_linear_to_release.swap(raw_prev_linear_contexts_);
    if (rolled_back_fences) {
      fences_to_release.swap(saved_slot_fences_);
    } else {
      // A successor may still traverse saved_slot_fences_ to reach an active
      // prior owner, so prune only fences whose owners already retired cleanly.
      for (SlotFence& fence : saved_slot_fences_) {
        if (fence.ctx != nullptr &&
            fence.ctx->retired_.load(std::memory_order_acquire) &&
            !fence.ctx->cancelled_ && !fence.ctx->aborted_ &&
            !fence.ctx->push_failed_) {
          fences_to_release.emplace_back(std::move(fence));
          fence = {};
        }
      }
    }
  }
  initial_plan_.reset();
  cold_kpool_tail_indices_ = torch::Tensor();
  cold_kpool_tail_values_ = torch::Tensor();
  compute_stream_ = nullptr;
  active_ = false;
  retired_.store(true, std::memory_order_release);
  release_restore_wait();
}

bool PrefillLayerwiseForwardContext::drain() {
  bool copied = true;
  if (enter_ready_.valid()) {
    copied = wait_for_copy(enter_ready_, /*layer_index=*/-1, "enter") && copied;
  }
  for (int64_t layer = 0; layer < static_cast<int64_t>(size()); ++layer) {
    const size_t idx = static_cast<size_t>(layer);
    copied = wait_for_copy(load_ready_[idx], layer, "H2D") && copied;
    std::shared_future<bool> save_future;
    {
      std::lock_guard<std::mutex> lock(owner_->sync_mutex_);
      save_future = save_ready_[idx];
    }
    copied = wait_for_copy(save_future, layer, "D2H") && copied;
  }
  return copied;
}

bool PrefillLayerwiseForwardContext::submit_final_save() {
  if (!active_ || owner_->failed_ ||
      current_layer_ + 1 != static_cast<int64_t>(size())) {
    abort();
    return false;
  }
  if (!save_layer(current_layer_)) {
    abort();
    return false;
  }
  compute_stream_ = nullptr;
  return true;
}

bool PrefillLayerwiseForwardContext::complete_and_retire() {
  if (!drain()) {
    abort();
    return false;
  }
  const bool pushed = wait_push_completion(std::nullopt);
  if (!pushed) {
    {
      std::lock_guard<std::mutex> lock(owner_->sync_mutex_);
      owner_->failed_ = true;
    }
    owner_->sync_cv_.notify_all();
    if (owner_->host_pool_.shared()) {
      owner_->host_pool_.fail();
    }
  }
  kpool_tail_resets_.clear();
  cold_kpool_tail_indices_ = torch::Tensor();
  cold_kpool_tail_values_ = torch::Tensor();
  std::vector<SlotFence> fences_to_release;
  std::vector<std::shared_ptr<PrefillLayerwiseForwardContext>>
      raw_full_to_release;
  std::vector<std::shared_ptr<PrefillLayerwiseForwardContext>>
      raw_linear_to_release;
  {
    std::lock_guard<std::mutex> lock(owner_->sync_mutex_);
    fences_to_release.swap(saved_slot_fences_);
    raw_full_to_release.swap(raw_prev_full_contexts_);
    raw_linear_to_release.swap(raw_prev_linear_contexts_);
  }
  initial_plan_.reset();
  active_ = false;
  retired_.store(true, std::memory_order_release);
  release_restore_wait();
  return pushed;
}

bool PrefillLayerwiseForwardContext::finish() {
  return submit_final_save() && complete_and_retire();
}

void PrefillLayerwiseForwardContext::abort() {
  if (retired_.load(std::memory_order_acquire)) {
    return;
  }
  cancel_or_abort_.store(true, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(owner_->sync_mutex_);
    aborted_ = true;
    push_failed_ = true;
    owner_->failed_ = true;
  }
  owner_->sync_cv_.notify_all();
  owner_->host_pool_.fail();

  if (async_mode_) {
    bool removed_from_queue = false;
    {
      std::lock_guard<std::mutex> lock(owner_->loader_mutex_);
      if (!loader_started_) {
        auto it = std::find_if(
            owner_->loader_queue_.begin(),
            owner_->loader_queue_.end(),
            [this](const std::shared_ptr<PrefillLayerwiseForwardContext>& ctx) {
              return ctx.get() == this;
            });
        if (it != owner_->loader_queue_.end()) {
          owner_->loader_queue_.erase(it);
          removed_from_queue = true;
        }
      }
    }
    if (removed_from_queue) {
      fulfill_remaining_loads(0, false);
    }
  }

  static_cast<void>(drain());
  kpool_tail_resets_.clear();
  cold_kpool_tail_indices_ = torch::Tensor();
  cold_kpool_tail_values_ = torch::Tensor();
  std::vector<SlotFence> fences_to_release;
  std::vector<std::shared_ptr<PrefillLayerwiseForwardContext>>
      raw_full_to_release;
  std::vector<std::shared_ptr<PrefillLayerwiseForwardContext>>
      raw_linear_to_release;
  {
    std::lock_guard<std::mutex> lock(owner_->sync_mutex_);
    fences_to_release.swap(saved_slot_fences_);
    raw_full_to_release.swap(raw_prev_full_contexts_);
    raw_linear_to_release.swap(raw_prev_linear_contexts_);
  }
  initial_plan_.reset();
  active_ = false;
  retired_.store(true, std::memory_order_release);
  release_restore_wait();
}

void PrefillLayerwiseForwardContext::notify_push_completion(
    std::optional<int64_t> layer,
    bool safe_to_reuse) {
  {
    std::lock_guard<std::mutex> lock(owner_->sync_mutex_);
    if (!safe_to_reuse ||
        (layer.has_value() &&
         (*layer < 0 || *layer >= static_cast<int64_t>(size())))) {
      push_failed_ = true;
      owner_->failed_ = true;
    } else if (layer.has_value()) {
      push_completed_layers_[static_cast<size_t>(*layer)] = true;
    } else {
      push_finished_ = true;
    }
  }
  owner_->sync_cv_.notify_all();
}

bool PrefillLayerwiseForwardContext::is_push_layer_complete_locked(
    int64_t layer_index) const {
  return push_failed_ || !expect_push_ || push_finished_ ||
         push_completed_layers_[static_cast<size_t>(layer_index)] != 0;
}

bool PrefillLayerwiseForwardContext::push_layer_complete(int64_t layer_index) {
  std::lock_guard<std::mutex> lock(owner_->sync_mutex_);
  return !push_failed_ && !owner_->failed_ &&
         (!expect_push_ || push_finished_ ||
          push_completed_layers_[static_cast<size_t>(layer_index)] != 0);
}

bool PrefillLayerwiseForwardContext::wait_push_completion(
    std::optional<int64_t> layer) {
  std::unique_lock<std::mutex> lock(owner_->sync_mutex_);
  if (!expect_push_) {
    return !push_failed_ && !owner_->failed_;
  }
  const bool completed = owner_->sync_cv_.wait_for(
      lock, std::chrono::milliseconds(kCopyStreamTimeoutMs), [this, layer]() {
        return push_failed_ || owner_->failed_ || aborted_ || cancelled_ ||
               push_finished_ ||
               (layer.has_value() &&
                push_completed_layers_[static_cast<size_t>(*layer)] != 0);
      });
  if (!completed) {
    LOG(ERROR) << "Timed out waiting for prefill KV PUSH completion, layer="
               << layer.value_or(-1);
    push_failed_ = true;
    owner_->failed_ = true;
  }
  return !push_failed_ && !owner_->failed_ && !aborted_;
}

bool PrefillLayerwiseForwardContext::wait_layer_save(
    int64_t layer_index,
    const PrefillLayerwiseForwardContext* waiter) {
  std::unique_lock<std::mutex> lock(owner_->sync_mutex_);
  const bool completed = owner_->sync_cv_.wait_for(
      lock, std::chrono::milliseconds(kCopyStreamTimeoutMs), [&] {
        if (owner_->failed_ || aborted_ || cancelled_) {
          return true;
        }
        if (waiter != nullptr && (waiter->cancelled_ || waiter->aborted_)) {
          return true;
        }
        return save_done_[static_cast<size_t>(layer_index)] != 0;
      });
  if (!completed) {
    LOG(ERROR) << "Timed out waiting for prefill KV D2H completion, layer="
               << layer_index;
    owner_->failed_ = true;
    return false;
  }
  if (owner_->failed_ || aborted_) {
    return false;
  }
  if (waiter != nullptr && (waiter->cancelled_ || waiter->aborted_)) {
    return false;
  }
  if (cancelled_) {
    return true;
  }
  return save_ok_[static_cast<size_t>(layer_index)] != 0;
}

bool PrefillLayerwiseForwardContext::wait_layer_released(
    int64_t layer_index,
    const PrefillLayerwiseForwardContext* waiter) {
  SlotFence fallback_fence;
  {
    std::unique_lock<std::mutex> lock(owner_->sync_mutex_);
    const bool completed = owner_->sync_cv_.wait_for(
        lock, std::chrono::milliseconds(kCopyStreamTimeoutMs), [&] {
          if (owner_->failed_ || aborted_ || cancelled_) {
            return true;
          }
          if (waiter != nullptr && (waiter->cancelled_ || waiter->aborted_)) {
            return true;
          }
          return save_done_[static_cast<size_t>(layer_index)] != 0 &&
                 is_push_layer_complete_locked(layer_index);
        });
    if (!completed) {
      LOG(ERROR) << "Timed out waiting for prefill KV layer release, layer="
                 << layer_index;
      owner_->failed_ = true;
      return false;
    }
    if (owner_->failed_ || aborted_ || push_failed_) {
      return false;
    }
    if (waiter != nullptr && (waiter->cancelled_ || waiter->aborted_)) {
      return false;
    }
    if (!cancelled_) {
      return save_ok_[static_cast<size_t>(layer_index)] != 0 && !push_failed_ &&
             !owner_->failed_;
    }
    const int32_t slot = layer_slots_[static_cast<size_t>(layer_index)];
    if (slot >= 0 && static_cast<size_t>(slot) < saved_slot_fences_.size()) {
      fallback_fence = saved_slot_fences_[static_cast<size_t>(slot)];
    }
  }
  if (fallback_fence.ctx != nullptr) {
    return fallback_fence.ctx->wait_layer_released(fallback_fence.layer,
                                                   waiter);
  }
  return true;
}

bool PrefillLayerwiseForwardContext::record_stream(int64_t /*layer_index*/,
                                                   Stream* /*stream*/) {
  LOG(ERROR) << "Prefill layerwise KV context is a load synchronizer, not an "
                "event recorder.";
  return false;
}

}  // namespace xllm
