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

#include "core/framework/parallel_state/musa/musa_shm_collective.h"

#include <fcntl.h>
#include <glog/logging.h>
#include <sched.h>
#include <sys/mman.h>
#include <torch/torch.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <new>
#include <random>
#include <thread>
#include <utility>

#include "core/util/scope_guard.h"

namespace xllm {
namespace {
constexpr int32_t kMaxShmRanks = 16;
constexpr int64_t kSlotBytes = 4 * 1024 * 1024;
static_assert(std::atomic<uint64_t>::is_always_lock_free);

std::string build_node_identity() {
  char hostname[256];
  if (gethostname(hostname, sizeof(hostname) - 1) != 0) {
    return "";
  }
  hostname[sizeof(hostname) - 1] = '\0';
  char ns_buf[128];
  const ssize_t ns_len = readlink("/proc/self/ns/ipc", ns_buf, sizeof(ns_buf));
  if (hostname[0] == '\0' || ns_len <= 0 ||
      static_cast<size_t>(ns_len) >= sizeof(ns_buf)) {
    return {};
  }
  return std::string(hostname) + ":" + std::string(ns_buf, ns_len);
}

void cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

}  // namespace

struct MusaShmCollective::Descriptor {
  Operation operation;
  torch::ScalarType dtype;
  int64_t elements;
  int64_t offset;
  int32_t root = -1;
  c10d::ReduceOp::RedOpType reduction = c10d::ReduceOp::SUM;

  bool operator==(const Descriptor&) const = default;
};

struct alignas(64) MusaShmCollective::ShmHeader final {
  std::atomic<bool> aborted{false};
  Descriptor descriptors[kMaxShmRanks];
  alignas(64) std::atomic<uint64_t> arrived[kMaxShmRanks];
  alignas(64) std::atomic<uint64_t> done[kMaxShmRanks];
};

MusaShmCollective::MusaShmCollective(int32_t rank,
                                     int32_t world_size,
                                     int32_t port,
                                     std::string group_name)
    : rank_(rank),
      world_size_(world_size),
      port_(port),
      group_name_(std::move(group_name)) {}

std::unique_ptr<MusaShmCollective> MusaShmCollective::create(
    int32_t rank,
    int32_t world_size,
    int32_t port,
    const std::string& group_name,
    c10d::PrefixStore& store) {
  if (world_size <= 1 || world_size > kMaxShmRanks) {
    return nullptr;
  }
  const std::string local_node_id = build_node_identity();
  const std::string host_key = "shm/node/" + std::to_string(rank);
  store.set(host_key,
            std::vector<uint8_t>(local_node_id.begin(), local_node_id.end()));
  bool same_node = !local_node_id.empty();
  for (int32_t r = 0; r < world_size; ++r) {
    const std::string peer_key = "shm/node/" + std::to_string(r);
    const std::vector<uint8_t> raw = store.get(peer_key);
    const std::string peer_id(raw.begin(), raw.end());
    if (peer_id.empty() || peer_id != local_node_id) {
      same_node = false;
    }
  }
  if (!same_node) {
    return nullptr;
  }

  auto collective = std::unique_ptr<MusaShmCollective>(
      new MusaShmCollective(rank, world_size, port, group_name));
  if (!collective->init_shm(store)) {
    return nullptr;
  }
  LOG(INFO) << "Single-node MUSA SHM collective enabled for group="
            << group_name << ", rank=" << rank << ", world_size=" << world_size;
  return collective;
}

MusaShmCollective::~MusaShmCollective() {
  if (shm_base_ != nullptr && shm_base_ != MAP_FAILED) {
    munmap(shm_base_, shm_total_bytes_);
    shm_base_ = nullptr;
  }
  if (shm_fd_ >= 0) {
    close(shm_fd_);
    shm_fd_ = -1;
  }
}

void MusaShmCollective::wait_for_seq(const std::atomic<uint64_t>& flag,
                                     uint64_t target,
                                     int32_t peer) const {
  for (int32_t spin = 0; spin < 8192; ++spin) {
    if (flag.load(std::memory_order_acquire) >= target) {
      return;
    }
    cpu_pause();
  }
  for (int32_t y = 0; y < 256; ++y) {
    if (flag.load(std::memory_order_acquire) >= target) {
      return;
    }
    sched_yield();
  }
  const auto deadline = std::chrono::steady_clock::now() + barrier_timeout_;
  auto delay = std::chrono::microseconds(20);
  while (flag.load(std::memory_order_acquire) < target) {
    TORCH_CHECK(!header_->aborted.load(std::memory_order_acquire),
                "MUSA SHM collective aborted: group=",
                group_name_,
                ", rank=",
                rank_);
    CHECK(std::chrono::steady_clock::now() < deadline)
        << "MUSA SHM collective timed out: group=" << group_name_
        << ", rank=" << rank_ << ", peer=" << peer << ", sequence=" << target;
    std::this_thread::sleep_for(delay);
    delay = std::min(delay * 2, std::chrono::microseconds(1000));
  }
}

bool MusaShmCollective::map_shm(const std::string& name) {
  if (rank_ != 0) {
    shm_fd_ = shm_open(name.c_str(), O_RDWR, 0600);
    if (shm_fd_ < 0) {
      LOG(WARNING) << "shm_open failed for " << name << ": errno=" << errno;
      return false;
    }
  } else {
    const int error =
        posix_fallocate(shm_fd_, 0, static_cast<off_t>(shm_total_bytes_));
    if (error != 0) {
      LOG(WARNING) << "Cannot reserve MUSA SHM " << name << ": error=" << error;
      return false;
    }
  }
  shm_base_ = mmap(nullptr,
                   shm_total_bytes_,
                   PROT_READ | PROT_WRITE,
                   MAP_SHARED,
                   shm_fd_,
                   0);
  if (shm_base_ == MAP_FAILED) {
    LOG(WARNING) << "mmap failed for " << name << ": errno=" << errno;
    shm_base_ = nullptr;
    return false;
  }
  if (rank_ == 0) {
    new (shm_base_) ShmHeader{};
  }
  return true;
}

bool MusaShmCollective::init_shm(c10d::Store& store) {
  if (store.getTimeout() > std::chrono::milliseconds::zero()) {
    barrier_timeout_ = std::min(barrier_timeout_, store.getTimeout());
  }
  shm_total_bytes_ =
      sizeof(ShmHeader) + static_cast<size_t>(world_size_) * kSlotBytes;
  const std::string prefix = "shm/";
  const std::string name_key = prefix + "shm_name";
  std::string name;
  ScopeGuard unlink_created([&] {
    if (rank_ == 0 && shm_fd_ >= 0) {
      shm_unlink(name.c_str());
    }
  });
  if (rank_ == 0) {
    // A killed creator can leave a name behind even after its PID is reused.
    std::random_device nonce;
    for (int32_t attempt = 0; attempt < 8; ++attempt) {
      name = "/xllm_pg_" + std::to_string(getpid()) + "_" +
             std::to_string(port_) + "_" + std::to_string(nonce());
      shm_fd_ = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
      if (shm_fd_ >= 0 || errno != EEXIST) {
        break;
      }
    }
    if (shm_fd_ < 0) {
      LOG(WARNING) << "shm_open failed for " << name << ": errno=" << errno;
    }
    if (shm_fd_ < 0 || !map_shm(name)) {
      store.set(name_key, std::vector<uint8_t>{});
      return false;
    }
    store.set(name_key, std::vector<uint8_t>(name.begin(), name.end()));
  } else {
    const auto raw = store.get(name_key);
    if (raw.empty()) {
      return false;
    }
    name.assign(raw.begin(), raw.end());
  }
  const bool attached = rank_ == 0 || map_shm(name);
  const std::string ready_prefix = prefix + "attached/";
  store.set(ready_prefix + std::to_string(rank_),
            std::vector<uint8_t>{static_cast<uint8_t>(attached)});
  bool all_attached = true;
  for (int32_t peer = 0; peer < world_size_; ++peer) {
    const auto status = store.get(ready_prefix + std::to_string(peer));
    if (status.empty() || !status.front()) {
      all_attached = false;
    }
  }
  if (!all_attached) {
    return false;
  }
  header_ = static_cast<ShmHeader*>(shm_base_);
  slots_base_ = static_cast<uint8_t*>(shm_base_) + sizeof(ShmHeader);
  return true;
}

uint8_t* MusaShmCollective::slot_ptr(int32_t r) const {
  return slots_base_ + static_cast<size_t>(r) * kSlotBytes;
}

void MusaShmCollective::enter_barrier(const Descriptor& descriptor) {
  TORCH_CHECK(!header_->aborted.load(std::memory_order_acquire),
              "MUSA SHM collective aborted: group=",
              group_name_);
  header_->descriptors[rank_] = descriptor;
  ++seq_;
  header_->arrived[rank_].store(seq_, std::memory_order_release);
  for (int32_t r = 0; r < world_size_; ++r) {
    if (r != rank_) {
      wait_for_seq(header_->arrived[r], seq_, r);
    }
  }
  // The acquire above publishes the descriptor and payload together. No
  // participant can reuse its slot until everyone has finished reading.
  for (int32_t peer = 0; peer < world_size_; ++peer) {
    if (!(header_->descriptors[peer] == descriptor)) {
      exit_barrier();
      TORCH_CHECK(false,
                  "MUSA SHM collective mismatch: group=",
                  group_name_,
                  ", rank=",
                  rank_,
                  ", peer=",
                  peer,
                  ", sequence=",
                  seq_);
    }
  }
}

void MusaShmCollective::exit_barrier() {
  header_->done[rank_].store(seq_, std::memory_order_release);
  for (int32_t r = 0; r < world_size_; ++r) {
    if (r != rank_) {
      wait_for_seq(header_->done[r], seq_, r);
    }
  }
}

void MusaShmCollective::broadcast(torch::Tensor& input, int32_t root_rank) {
  CHECK(input.device().is_cpu());
  CHECK_GE(root_rank, 0);
  CHECK_LT(root_rank, world_size_);
  std::lock_guard<std::mutex> lock(mu_);
  auto buffer = input.contiguous();
  uint8_t* data = static_cast<uint8_t*>(buffer.data_ptr());
  const int64_t bytes = static_cast<int64_t>(buffer.nbytes());
  for (int64_t offset = 0; offset == 0 || offset < bytes;
       offset += kSlotBytes) {
    const int64_t size = std::min(kSlotBytes, bytes - offset);
    if (size && rank_ == root_rank) {
      std::memcpy(slot_ptr(root_rank), data + offset, size);
    }
    enter_barrier({Operation::Broadcast,
                   buffer.scalar_type(),
                   buffer.numel(),
                   offset,
                   root_rank});
    if (size && rank_ != root_rank) {
      std::memcpy(data + offset, slot_ptr(root_rank), size);
    }
    exit_barrier();
  }
  if (!input.is_contiguous() && rank_ != root_rank) {
    input.copy_(buffer);
  }
}

void MusaShmCollective::allgather(const torch::Tensor& input,
                                  std::vector<torch::Tensor>& outputs) {
  CHECK_EQ(outputs.size(), world_size_);
  for (const auto& output : outputs) {
    CHECK(output.device().is_cpu() && output.is_contiguous());
    CHECK_EQ(output.scalar_type(), input.scalar_type());
    CHECK_EQ(output.sizes(), input.sizes());
  }
  const auto buffer = input.contiguous();
  const uint8_t* data = static_cast<const uint8_t*>(buffer.const_data_ptr());
  const int64_t bytes = static_cast<int64_t>(buffer.nbytes());
  std::lock_guard<std::mutex> lock(mu_);
  for (int64_t offset = 0; offset == 0 || offset < bytes;
       offset += kSlotBytes) {
    const int64_t size = std::min(kSlotBytes, bytes - offset);
    if (size) {
      std::memcpy(slot_ptr(rank_), data + offset, size);
    }
    enter_barrier(
        {Operation::AllGather, buffer.scalar_type(), buffer.numel(), offset});
    for (int32_t peer = 0; size && peer < world_size_; ++peer) {
      uint8_t* dst = static_cast<uint8_t*>(outputs[peer].data_ptr());
      std::memcpy(dst + offset, slot_ptr(peer), size);
    }
    exit_barrier();
  }
}

// A negative target means every rank consumes the reduction. Each peer reads
// only the published slots, which remain immutable until the exit barrier.
void MusaShmCollective::reduce(const torch::Tensor& input,
                               torch::Tensor& output,
                               int32_t target,
                               c10d::ReduceOp op) {
  // A local reduction error invalidates this mapping. Wake peers waiting for
  // either the payload or the completion signal, including on empty inputs.
  ScopeGuard abort_on_failure(
      [this] { header_->aborted.store(true, std::memory_order_release); });
  TORCH_CHECK(
      op.op_ == c10d::ReduceOp::SUM || op.op_ == c10d::ReduceOp::PRODUCT ||
          op.op_ == c10d::ReduceOp::MIN || op.op_ == c10d::ReduceOp::MAX,
      "Unsupported SHM reduce op: ",
      static_cast<int32_t>(op.op_));
  const int64_t elements = kSlotBytes / input.element_size();
  const auto dtype = input.scalar_type();
  const bool promote = dtype == torch::kBFloat16 || dtype == torch::kFloat16;
  const auto src = input.contiguous().view({-1});
  auto dst = output.contiguous().view({-1});
  const auto operation =
      target < 0 ? Operation::AllReduce : Operation::ReduceScatter;
  for (int64_t start = 0; start == 0 || start < src.numel();
       start += elements) {
    const int64_t count = std::min(elements, src.numel() - start);
    const auto chunk = src.narrow(0, start, count);
    if (count) {
      std::memcpy(slot_ptr(rank_), chunk.const_data_ptr(), chunk.nbytes());
    }
    enter_barrier({operation, dtype, src.numel(), start, target, op.op_});
    if (count && (target < 0 || target == rank_)) {
      auto slot = [&](int32_t peer) {
        return torch::from_blob(slot_ptr(peer), {count}, src.options());
      };
      auto result = dst.narrow(0, start, count);
      auto sum = promote ? slot(0).to(torch::kFloat32) : result.copy_(slot(0));
      for (int32_t peer = 1; peer < world_size_; ++peer) {
        const auto other = slot(peer);
        switch (op.op_) {
          case c10d::ReduceOp::SUM:
            sum.add_(other);
            break;
          case c10d::ReduceOp::PRODUCT:
            sum.mul_(other);
            break;
          case c10d::ReduceOp::MIN:
            torch::minimum_out(sum, sum, other);
            break;
          case c10d::ReduceOp::MAX:
            torch::maximum_out(sum, sum, other);
            break;
          default:
            TORCH_INTERNAL_ASSERT(false, "Unexpected validated SHM reduction");
        }
      }
      if (promote) {
        result.copy_(sum);
      }
    }
    exit_barrier();
  }
  if (!output.is_contiguous()) {
    output.copy_(dst.view(output.sizes()));
  }
  abort_on_failure.dismiss();
}

void MusaShmCollective::allreduce(torch::Tensor& input, c10d::ReduceOp op) {
  std::lock_guard<std::mutex> lock(mu_);
  reduce(input, input, /*target=*/-1, op);
}

void MusaShmCollective::reduce_scatter(const torch::Tensor& input,
                                       torch::Tensor& output) {
  CHECK(output.device().is_cpu());
  CHECK_EQ(input.scalar_type(), output.scalar_type());
  CHECK_EQ(input.numel(), output.numel() * world_size_);
  std::lock_guard<std::mutex> lock(mu_);
  const auto slices = input.contiguous().view({world_size_, output.numel()});
  for (int32_t target = 0; target < world_size_; ++target) {
    reduce(slices[target], output, target, c10d::ReduceOp::SUM);
  }
}

}  // namespace xllm
