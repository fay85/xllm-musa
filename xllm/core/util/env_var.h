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

#pragma once

#include <array>
#include <optional>
#include <string>

namespace xllm {
namespace util {

bool get_bool_env(const std::string& key, bool defaultValue);

// Get an integer value from an environment variable.
// Returns the default value if the environment variable is not set or cannot be
// parsed.
int64_t get_int_env(const std::string& key, int64_t defaultValue);

std::string get_string_env(const std::string& name);
std::optional<std::string> get_optional_string_env(const std::string& name);

// Get the timeout in seconds for process group test operations.
// This timeout is used when waiting for process group initialization tests
// to complete in multi-device/multi-node scenarios. The default value is 4
// seconds, but can be overridden by setting the
// XLLM_PROCESS_GROUP_ASYNC_TIMEOUT_SECONDS environment variable. This is
// particularly useful in multi-node multi-device communication scenarios
// where network latency may cause the default 4-second timeout to be
// insufficient.
int64_t get_process_group_test_timeout_seconds();

// Whether Mooncake Store prefetch diagnostics are enabled. Basic GET block
// counters, session distributions and Master summary metrics always update.
// Enables prefetch diagnostics (default false, read once per process).
// Both modes collect replica tiers from the same Mooncake GET.
bool store_prefetch_stats_enabled();

// Max local ranks per machine that initialize a zero-capacity Store client
// and join Store Get/Put round-robin (env XLLM_STORE_IO_RANKS_PER_NODE).
// 0 (default) = all local ranks on each machine; 1 = single-worker rollback.
int32_t store_io_ranks_per_node();

// Whether per-machine multi-rank Store Get/Put round-robin is enabled.
bool store_io_rr_enabled();

// Whether per-rank StoreIoScheduler queueing/batching is enabled
// (env XLLM_STORE_IO_SCHEDULER, default true). Set to false/0 to fall back
// to direct Mooncake SDK batch_put/batch_get calls.
bool store_io_scheduler_enabled();

// Relative attention-pair and remote-KV-row costs, cached for all CP ranks.
const std::array<double, 2>& get_musa_pcp_costs();

}  // namespace util
}  // namespace xllm
