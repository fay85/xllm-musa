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

#pragma once

#include <cstddef>

#pragma push_macro("BLOCK_SIZE")
#include <Mooncake/mooncake-store/include/real_client.h>
#pragma pop_macro("BLOCK_SIZE")

#include <torch/torch.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "framework/kv_cache_transfer/kv_cache_store_transport.h"

namespace mooncake {
class RealClient;
}  // namespace mooncake

namespace xllm {
struct StoreBatchGetResult;
class StoreIoScheduler;

namespace proto {
class EncoderItemTrace;
}

struct MooncakeStoreBackendConfig {
  std::string localhost_name;
  std::string protocol;
  std::string rdma_devices;
  std::string metadata_server;
  std::string master_server_address;
  int32_t replica_num = 1;
  size_t global_segment_size = 0;
  std::function<void()> io_thread_init;
};

class MooncakeStoreBackend final : public KVCacheStoreTransport {
 public:
  MooncakeStoreBackend() = default;
  ~MooncakeStoreBackend() override;

  bool init(const MooncakeStoreBackendConfig& config,
            const std::vector<StoreRegisteredRange>& ranges);
  std::vector<uint8_t> batch_put(
      const std::vector<std::string>& keys,
      const std::vector<MultiBuffer>& buffers) override;
  std::vector<uint8_t> batch_get(const std::vector<std::string>& keys,
                                 const std::vector<MultiBuffer>& buffers,
                                 StoreGetStats* stats = nullptr) override;
  std::vector<uint8_t> batch_probe(const std::vector<std::string>& keys,
                                   BlockType recovery_type,
                                   size_t block_count,
                                   size_t swa_width,
                                   size_t swa_stride) override;

  std::optional<torch::Device> blob_device() const { return blob_device_; }
  struct Blob {
    std::string key;
    MultiBuffer buffer;
    size_t bytes = 0;
    const char* result = "disabled";
  };
  // Reserve disjoint ranges within the registered payload after sizing each
  // key.
  void get_blobs(std::vector<Blob>& blobs,
                 StoreRegisteredRange payload,
                 const std::function<MultiBuffer(size_t, size_t)>& reserve);
  struct BlobWrite {
    std::string key;
    MultiBuffer buffer;
    size_t bytes = 0;
    proto::EncoderItemTrace* trace = nullptr;
  };
  // The caller holds the registered Host pages until this call returns.
  void put_blobs(std::vector<BlobWrite>& writes);
  std::shared_ptr<const void> register_blob_payload(
      const torch::Tensor& payload);

 private:
  struct FailedRegistrations {
    std::mutex mutex;
    std::vector<torch::Tensor> payloads;
  };

  void unregister_ranges();
  std::vector<uint8_t> execute_batch_put(
      const std::vector<std::string>& keys,
      const std::vector<MultiBuffer>& buffers);
  StoreBatchGetResult execute_batch_get(
      const std::vector<std::string>& keys,
      const std::vector<MultiBuffer>& buffers);

  mooncake::ReplicateConfig rep_config_;
  mooncake::ExistOptions exist_options_;
  // Destroyed last: keep any buffer that failed registration or
  // deregistration alive until after client_ptr_ tears down.
  std::shared_ptr<FailedRegistrations> failed_registrations_ =
      std::make_shared<FailedRegistrations>();
  std::shared_ptr<mooncake::RealClient> client_ptr_;
  std::shared_ptr<StoreIoScheduler> io_scheduler_;
  std::vector<StoreRegisteredRange> registered_ranges_;
  std::mutex registration_mutex_;
  std::optional<torch::Device> blob_device_;
};

}  // namespace xllm
