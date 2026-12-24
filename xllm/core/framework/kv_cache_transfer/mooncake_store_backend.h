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

  bool blob_enabled() {
    std::lock_guard<std::mutex> lock(blob_mutex_);
    return client_ptr_ && !failed_blob_.defined();
  }
  void enable_encoder_metrics(int32_t rank);
  torch::Tensor get_blob(const std::string& key,
                         size_t limit,
                         const char*& result,
                         proto::EncoderItemTrace* trace = nullptr);
  void put_blob(const std::string& key,
                const torch::Tensor& bytes,
                proto::EncoderItemTrace* trace = nullptr);

 private:
  bool register_blob(const torch::Tensor& data);
  void unregister_blob(const torch::Tensor& data,
                       proto::EncoderItemTrace* trace = nullptr) noexcept;
  void unregister_ranges();

 private:
  mooncake::ReplicateConfig rep_config_;
  mooncake::ExistOptions exist_options_;
  // Retain a possibly still registered buffer until the client is destroyed.
  torch::Tensor failed_blob_;
  std::shared_ptr<mooncake::RealClient> client_ptr_;
  std::vector<StoreRegisteredRange> registered_ranges_;
  std::mutex blob_mutex_;
  std::string encoder_rank_;
};

}  // namespace xllm
