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

#include "framework/kv_cache/host_cache_plan.h"

#include <glog/logging.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

#include "framework/block/block_utils.h"
#include "framework/config/model_config.h"
#include "framework/kv_cache/deepseek_v4_cache_geometry.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "platform/platform.h"
#include "util/utils.h"

namespace xllm {

namespace {

int64_t common_span(int64_t a, int64_t b) {
  const int64_t factor = a / std::gcd(a, b);
  CHECK_LE(factor, std::numeric_limits<int64_t>::max() / b);
  return factor * b;
}

size_t parse_counter(const std::string& value,
                     const std::filesystem::path& path) {
  size_t bytes = 0;
  const auto result =
      std::from_chars(value.data(), value.data() + value.size(), bytes);
  CHECK(result.ec == std::errc{} && result.ptr == value.data() + value.size())
      << "Invalid memory counter in " << path << ": " << value;
  return bytes;
}

std::string read_counter(const std::filesystem::path& path) {
  std::ifstream file(path);
  std::string value;
  PCHECK(file.is_open()) << "Cannot open memory counter " << path;
  CHECK(std::getline(file, value)) << "Cannot read memory counter " << path;
  return value;
}

struct MemoryUsage {
  size_t total;
  size_t used;
};

size_t headroom(MemoryUsage usage, double utilization) {
  const size_t cap =
      static_cast<size_t>(static_cast<long double>(usage.total) * utilization);
  return cap > usage.used ? cap - usage.used : 0;
}

bool is_v1_unlimited(size_t bytes) {
  // v1's unlimited sentinel is LONG_MAX rounded down to a whole page.
  const size_t page_size = static_cast<size_t>(host_page_size());
  return bytes >= std::numeric_limits<long>::max() / page_size * page_size;
}

void check_v1_host_memory_fallback(const std::filesystem::path& mount) {
  // A namespace can show "/" in mountinfo even when an ancestor has a
  // limit. memory.stat includes that limit but not the ancestor's usage.
  const auto path = mount / "memory.stat";
  std::ifstream file(path);
  PCHECK(file.is_open()) << "Cannot open " << path;
  constexpr std::string_view kPrefix = "hierarchical_memory_limit ";
  std::string line;
  while (std::getline(file, line)) {
    if (!line.starts_with(kPrefix)) {
      continue;
    }
    const size_t limit = parse_counter(line.substr(kPrefix.size()), path);
    CHECK(is_v1_unlimited(limit))
        << "Cannot size Host cache from host memory: hidden finite cgroup v1 "
           "ancestor limit of "
        << limit << " bytes. Configure a finite container memory limit.";
    return;
  }
  LOG(FATAL) << "Missing hierarchical_memory_limit in " << path;
}

std::optional<MemoryUsage> read_cgroup_memory(
    const std::filesystem::path& group,
    bool unified) {
  const auto limit = group / (unified ? "memory.max" : "memory.limit_in_bytes");
  const std::string value = read_counter(limit);
  if (unified && value == "max") {
    return std::nullopt;
  }
  const size_t bytes = parse_counter(value, limit);
  if (!unified && is_v1_unlimited(bytes)) {
    return std::nullopt;
  }
  const auto used =
      group / (unified ? "memory.current" : "memory.usage_in_bytes");
  return MemoryUsage{bytes, parse_counter(read_counter(used), used)};
}

MemoryUsage read_host_memory(const std::filesystem::path& path) {
  std::ifstream file(path);
  CHECK(file.is_open()) << "Cannot open " << path;
  std::optional<size_t> total;
  std::optional<size_t> available;
  std::string line;
  while (std::getline(file, line)) {
    std::istringstream fields(line);
    std::string key, value, unit;
    fields >> key;
    if (key != "MemTotal:" && key != "MemAvailable:") {
      continue;
    }
    CHECK((fields >> value >> unit) && unit == "kB")
        << "Invalid " << key << " in " << path;
    const size_t kib = parse_counter(value, path);
    constexpr size_t kBytesPerKiB = 1024;
    CHECK_LE(kib, std::numeric_limits<size_t>::max() / kBytesPerKiB) << path;
    (key == "MemTotal:" ? total : available) = kib * kBytesPerKiB;
    if (total && available) {
      break;
    }
  }
  CHECK(total && available && *total > 0 && *available <= *total)
      << "Invalid or missing MemTotal/MemAvailable in " << path;
  return {*total, *total - *available};
}

std::filesystem::path resolve_cgroup_path(
    const std::filesystem::path& mount,
    const std::filesystem::path& membership,
    const std::filesystem::path& mountinfo) {
  std::ifstream mounts(mountinfo);
  CHECK(mounts.is_open()) << "Cannot open " << mountinfo;
  std::string line;
  while (std::getline(mounts, line)) {
    std::istringstream fields(line);
    std::string id, parent, device, root, mount_point;
    if (!(fields >> id >> parent >> device >> root >> mount_point) ||
        mount != mount_point) {
      continue;
    }
    // A container can expose only its cgroup subtree at the mount point.
    const auto relative = membership.lexically_relative(root);
    if (!relative.empty() && *relative.begin() != "..") {
      return relative == "." ? mount : (mount / relative).lexically_normal();
    }
    break;
  }
  // A cgroup namespace already reports membership relative to its root.
  return membership == "/"
             ? mount
             : (mount / membership.relative_path()).lexically_normal();
}

}  // namespace

size_t detail::available_host_cache_bytes(
    double utilization,
    const std::filesystem::path& proc,
    const std::filesystem::path& cgroup_root) {
  const auto membership_file = proc / "self/cgroup";
  std::ifstream membership(membership_file);
  CHECK(membership.is_open()) << "Cannot open " << membership_file;
  std::string line;
  bool unified = true;
  std::filesystem::path membership_path;
  while (std::getline(membership, line)) {
    if (line.starts_with("0::")) {
      membership_path = line.substr(3);
      continue;
    }
    const size_t first = line.find(':');
    const size_t second = line.find(':', first + 1);
    if (first == std::string::npos || second == std::string::npos) {
      continue;
    }
    const std::string controllers =
        "," + line.substr(first + 1, second - first - 1) + ",";
    if (controllers.find(",memory,") != std::string::npos) {
      // In a hybrid hierarchy the memory controller belongs to v1.
      unified = false;
      membership_path = line.substr(second + 1);
      break;
    }
  }
  CHECK(membership_path.is_absolute())
      << "Cannot locate the memory cgroup in " << membership_file;
  const auto mount = unified ? cgroup_root : cgroup_root / "memory";
  auto group =
      resolve_cgroup_path(mount, membership_path, proc / "self/mountinfo");
  const auto relative = group.lexically_relative(mount);
  CHECK(!relative.empty() && *relative.begin() != "..")
      << "Memory cgroup " << group << " is outside " << mount;
  std::optional<MemoryUsage> limiting;
  for (;;) {
    // Linux's actual v2 hierarchy root has no cgroup.type or memory.max.
    // A namespace's apparent root can be a limited non-root cgroup.
    if (unified && group == mount &&
        !std::filesystem::exists(group / "memory.max") &&
        !std::filesystem::exists(group / "cgroup.type") &&
        std::filesystem::exists(group / "cgroup.controllers")) {
      break;
    }
    const auto usage = read_cgroup_memory(group, unified);
    if (usage && (!limiting || headroom(*usage, utilization) <
                                   headroom(*limiting, utilization))) {
      limiting = usage;
    }
    if (group == mount) {
      // The actual v2 root exits above. Here a v2 mount hides its ancestors.
      CHECK(!unified || limiting.has_value())
          << "Cannot size Host cache from host memory: the visible cgroup v2 "
             "subtree has no finite memory.max and its ancestors are hidden. "
             "Configure a finite container memory limit for automatic sizing.";
      break;
    }
    group = group.parent_path();
  }
  if (!unified && !limiting) {
    check_v1_host_memory_fallback(mount);
  }
  const MemoryUsage usage =
      limiting ? *limiting : read_host_memory(proc / "meminfo");
  const size_t budget = headroom(usage, utilization);
  LOG(INFO) << "[KVCacheInit] component=worker tier=host event=budget "
               "budget_source="
            << (limiting ? "cgroup" : "host") << " total_bytes=" << usage.total
            << " used_bytes=" << usage.used << " utilization=" << utilization
            << " budget_bytes=" << budget;
  LOG_IF(WARNING, !limiting)
      << "Concurrent instances using budget_source=host can count the same "
         "available memory. Set a separate finite cgroup memory limit for "
         "each instance sharing this host.";
  return budget;
}

CacheBlockCounts host_cache_block_ratios(const HostCachePlan& target,
                                         int64_t kv_width,
                                         int64_t prefill_chunk) {
  CHECK_GT(kv_width, 0);
  const bool has_swa = target.block_counts.contains(BlockType::SWA);
  const bool has_linear = target.block_counts.contains(BlockType::LINEAR);
  int64_t span = kv_width;
  if (has_swa) {
    CHECK_GT(target.window_block_size, 0);
    span = common_span(span, target.window_block_size);
  }
  if (has_linear) {
    CHECK_GT(prefill_chunk, 0);
    CHECK_EQ(prefill_chunk % kv_width, 0)
        << "Prefill chunk size must be a multiple of the logical Host KV "
           "width.";
    span = common_span(span, prefill_chunk);
  } else if (has_swa && prefill_chunk > span) {
    // Budget whole logical blocks per chunk, including for an unaligned cap.
    span *= prefill_chunk / span;
  }
  CacheBlockCounts ratios{{BlockType::KV, span / kv_width}};
  if (has_swa) {
    int64_t blocks = span / target.window_block_size;
    if (prefill_chunk > 0) {
      // Retain one sliding-window tail per chunk. Overlapping windows never
      // require more SWA slots than the full span.
      const int64_t chunks = 1 + (span - 1) / prefill_chunk;
      const int64_t window_blocks =
          get_swa_blocks_per_seq(target.window_size, target.window_block_size);
      if (window_blocks <= blocks / chunks) {
        blocks = chunks * window_blocks;
      }
    }
    ratios.emplace(BlockType::SWA, blocks);
  }
  if (has_linear) {
    ratios.emplace(BlockType::LINEAR, span / prefill_chunk);
  }
  return ratios;
}

int64_t host_cache_base_groups(const CacheBlockCounts& base,
                               const CacheBlockCounts& ratios) {
  int64_t groups = 0;
  for (const auto& [type, per_group] : ratios) {
    const int64_t blocks = base.at(type);
    CHECK_GT(blocks, 0);
    groups = std::max(groups, 1 + (blocks - 1) / per_group);
  }
  return groups;
}

int64_t host_cache_groups_for_budget(
    size_t budget,
    int64_t base_groups,
    const std::function<size_t(int64_t)>& bytes_for_groups) {
  const size_t group_bytes = bytes_for_groups(1);
  CHECK_GT(group_bytes, 0U);
  CHECK_GT(base_groups, 0);
  CHECK_LT(base_groups, std::numeric_limits<int32_t>::max());
  CHECK_LE(bytes_for_groups(base_groups + 1), budget)
      << "Host cache budget must fit more than the base groups.";
  int64_t low = base_groups + 1;
  int64_t high = std::numeric_limits<int32_t>::max();
  while (low < high) {
    const int64_t middle = low + (high - low + 1) / 2;
    if (bytes_for_groups(middle) <= budget) {
      low = middle;
    } else {
      high = middle - 1;
    }
  }
  return low;
}

HostCacheBudget plan_host_cache_budget(double host_utilization,
                                       double store_utilization,
                                       size_t base_bytes) {
  CHECK_GT(host_utilization, 0.0);
  CHECK_LE(host_utilization, 1.0);
  CHECK_GE(store_utilization, 0.0);
  CHECK_LT(store_utilization, 1.0);
  const size_t available = detail::available_host_cache_bytes(
      host_utilization, "/proc", "/sys/fs/cgroup");
  CHECK_GE(available, base_bytes) << "Insufficient memory for base Host cache.";
  constexpr size_t kGiB = 1024ULL * 1024 * 1024;
  const size_t remaining = available - base_bytes;
  const size_t store_bytes =
      static_cast<size_t>(static_cast<long double>(remaining) *
                          store_utilization) /
      kGiB * kGiB;
  CHECK(store_utilization == 0.0 || store_bytes >= kGiB)
      << "Mooncake Store contribution must be at least 1 GiB.";
  return {available - store_bytes, store_bytes};
}

bool uses_dsv41_swa_compaction(std::string_view model_type) {
  const auto& model_config = ModelConfig::get_instance();
  const auto& impl = model_config.model_impl();
  const bool python = ModelConfig::is_python_model_impl(impl);
  return model_config.enable_swa_bounded_replay() &&
         util::is_deepseek_v41_family_model_type(model_type) &&
         ((Platform::is_mlu() && !python) ||
          (Platform::is_npu() && python &&
           !ModelConfig::is_python_v2_model_impl(impl)) ||
          (Platform::is_musa() && ModelConfig::is_python_v2_model_impl(impl)));
}

HostCachePlan build_host_cache_plan(const std::vector<KVCache>& caches,
                                    const KVCacheShape& shape,
                                    const KVCacheCreateOptions& options,
                                    InstanceRole instance_role,
                                    const HostCachePlan* target_plan) {
  HostCachePlan plan;
  plan.block_size = options.block_size();
  plan.window_size = options.window_size();
  plan.window_block_size =
      options.block_size() * shape.replicated_block_pages();
  for (const KVCache& cache : caches) {
    for (const BlockType type :
         {BlockType::KV, BlockType::SWA, BlockType::LINEAR}) {
      const BlockTypeTensorMap tensors =
          cache.get_block_type_tensors(type, /*checkpoint_row=*/0);
      for (const auto& [role, tensor] : tensors) {
        const torch::Tensor view =
            shape.has_grouped_cache_layout()
                ? tensor
                : fold_tensor_rows_for_transfer(
                      tensor, role, shape.replicated_block_pages());
        CHECK_GT(view.dim(), 1);
        CHECK_GT(view.size(0), 0);
        const auto [it, inserted] =
            plan.block_counts.emplace(type, view.size(0));
        CHECK(inserted || it->second == view.size(0))
            << "Persistent planes of a resource must share logical block IDs.";
      }
    }
  }

  if (shape.has_grouped_cache_layout()) {
    const bool npu_dsv4 =
        !util::is_deepseek_v41_family_model_type(options.model_type()) &&
        Platform::is_npu();
    plan.block_size = dsv4_kv_block_size(npu_dsv4);
    plan.window_block_size = dsv4_swa_block_size();
  }

  if (instance_role == InstanceRole::DECODE) {
    plan.block_counts.erase(BlockType::LINEAR);
  }
  if (uses_dsv41_swa_compaction(options.model_type())) {
    // DeepSeek-V4.1 bounded replay skips consumer-layer SWA writes and
    // rebuilds device SWA privately on prefix hits; avoid reserving dead SWA
    // capacity in the shared Host arena and Store index.
    plan.block_counts.erase(BlockType::SWA);
  }
  if (target_plan != nullptr && plan.block_counts.count(BlockType::KV) != 0 &&
      target_plan->block_counts.count(BlockType::KV) != 0) {
    CHECK_EQ(plan.block_size, target_plan->block_size)
        << "Target/draft KV must share the block size.";
    CHECK_GE(plan.block_counts.at(BlockType::KV),
             target_plan->block_counts.at(BlockType::KV))
        << "Draft KV must cover every target logical block ID.";
  }

  return plan;
}

}  // namespace xllm
