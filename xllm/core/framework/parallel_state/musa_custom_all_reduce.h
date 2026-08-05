#pragma once

#include <torch/torch.h>
#include <torch/csrc/distributed/c10d/Store.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace xllm {

class MusaCustomAllReduce {
 public:
  MusaCustomAllReduce(int32_t rank,
                      int32_t world_size,
                      const std::string& group_name,
                      const torch::Device& device,
                      c10::intrusive_ptr<c10d::Store> store);
  ~MusaCustomAllReduce();

  MusaCustomAllReduce(const MusaCustomAllReduce&) = delete;
  MusaCustomAllReduce& operator=(const MusaCustomAllReduce&) = delete;

  bool enabled() const { return enabled_; }

  std::optional<torch::Tensor> allreduce(
      torch::Tensor& input,
      const std::optional<torch::Tensor>& output = std::nullopt);
  // Finalize the IPC metadata collected while a device graph was captured.
  // This must run after capture_end() and before the first graph replay.
  void finalize_graph_buffers();

  // Finalize all enabled custom-allreduce instances in this process. Graph
  // capture is owned by the runtime executor, while the process-group owns
  // the communicator, so this small registry bridges the two layers.
  friend void finalize_musa_custom_allreduce_graphs();

 private:
  bool should_use(const torch::Tensor& input) const;
  void init(const std::string& so_path);
  std::vector<int64_t> create_shared_buffer(int64_t size_in_bytes,
                                            const std::string& name);
  std::vector<uint8_t> tensor_to_bytes(const torch::Tensor& tensor) const;
  torch::Tensor bytes_to_tensor(const std::vector<uint8_t>& bytes) const;
  std::vector<uint8_t> serialize_graph_metadata(
      const std::vector<int64_t>& handles,
      const std::vector<int64_t>& offsets) const;
  std::tuple<std::vector<int64_t>, std::vector<int64_t>>
  deserialize_graph_metadata(const std::vector<uint8_t>& bytes) const;

  int32_t rank_ = 0;
  int32_t world_size_ = 0;
  std::string group_name_;
  torch::Device device_;
  c10::intrusive_ptr<c10d::Store> store_;

  bool enabled_ = false;
  bool fully_connected_ = true;
  int64_t max_size_bytes_ = 8 * 1024 * 1024;
  bool size_aware_algorithm_ = false;
  int64_t one_stage_max_bytes_ = 64 * 1024;
  int32_t selected_algorithm_ = -1;
  int64_t custom_ar_handle_ = 0;
  std::vector<int64_t> meta_ptrs_;
  std::vector<int64_t> buffer_ptrs_;
  torch::Tensor rank_data_;
  int64_t graph_capture_generation_ = 0;
};

// Called by the graph executor after capture_end() and before replay. It is a
// no-op when custom all-reduce is disabled or no graph all-reduce was captured.
void finalize_musa_custom_allreduce_graphs();

}  // namespace xllm
