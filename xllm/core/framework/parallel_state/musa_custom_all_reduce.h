#pragma once

#include <torch/torch.h>
#include <torch/csrc/distributed/c10d/Store.hpp>

#include <cstdint>
#include <optional>
#include <string>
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

  std::optional<torch::Tensor> allreduce(torch::Tensor& input);

 private:
  bool should_use(const torch::Tensor& input) const;
  void init(const std::string& so_path);
  std::vector<int64_t> create_shared_buffer(int64_t size_in_bytes,
                                            const std::string& name);
  std::vector<uint8_t> tensor_to_bytes(const torch::Tensor& tensor) const;
  torch::Tensor bytes_to_tensor(const std::vector<uint8_t>& bytes) const;

  int32_t rank_ = 0;
  int32_t world_size_ = 0;
  std::string group_name_;
  torch::Device device_;
  c10::intrusive_ptr<c10d::Store> store_;

  bool enabled_ = false;
  bool fully_connected_ = true;
  int64_t max_size_bytes_ = 8 * 1024 * 1024;
  int64_t custom_ar_handle_ = 0;
  std::vector<int64_t> meta_ptrs_;
  std::vector<int64_t> buffer_ptrs_;
  torch::Tensor rank_data_;
};

}  // namespace xllm
