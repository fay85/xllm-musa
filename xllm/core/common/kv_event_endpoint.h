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

#include <arpa/inet.h>

#include <charconv>
#include <cstdint>
#include <optional>
#include <string>

namespace xllm {

// Router and Engine derive the same KV event listener from the inference
// address.
#ifdef XLLM_ENABLE_ZMQ
constexpr int32_t kDefaultKVZmqPortOffset = 1000;
#else
constexpr int32_t kDefaultKVZmqPortOffset = 0;
#endif

// Derive a dedicated TCP port from the registered inference address. Accept
// only a concrete IPv4 host, never a wildcard, URI or arbitrary bind target.
inline std::optional<std::string> kv_event_endpoint(
    const std::string& inference,
    int32_t offset) {
  auto split = inference.rfind(':');
  if (split == std::string::npos || inference.find('\0') != std::string::npos ||
      offset <= 0 || offset >= 65535) {
    return std::nullopt;
  }
  const auto host = inference.substr(0, split);
  in_addr address{};
  if (inet_pton(AF_INET, host.c_str(), &address) != 1 ||
      address.s_addr == INADDR_ANY) {
    return std::nullopt;
  }
  uint32_t port = 0;
  const auto* end = inference.data() + inference.size();
  const auto parsed = std::from_chars(inference.data() + split + 1, end, port);
  if (parsed.ec != std::errc() || parsed.ptr != end || port == 0 ||
      port > 65535u - static_cast<uint32_t>(offset)) {
    return std::nullopt;
  }
  return "tcp://" + host + ":" + std::to_string(port + offset);
}

}  // namespace xllm
