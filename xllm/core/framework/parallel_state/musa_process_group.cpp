/* Copyright 2026 The xLLM Authors.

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

#include "core/framework/parallel_state/musa_process_group.h"

#include <chrono>
#include <thread>

namespace xllm {

c10::intrusive_ptr<c10d::PrefixStore> make_musa_group_store(
    const c10::intrusive_ptr<c10d::Store>& store,
    const std::string& group_name,
    int32_t rank,
    int32_t world_size) {
  const auto prefix =
      "xllm/musa_pg/" + group_name + "/" + std::to_string(world_size) + "/";
  const auto timeout = store->getTimeout();
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  auto expired = [&] {
    return timeout != c10d::Store::kNoTimeout &&
           std::chrono::steady_clock::now() >= deadline;
  };

  // A generation has one terminal decision. A timeout and the last join
  // compete for the same transition, so a withdrawn rank cannot be counted.
  std::string instance;
  std::vector<std::string> peers;
  if (rank == 0) {
    instance = prefix + std::to_string(store->add(prefix + "generation", 1));
    store->set(instance + "/state", "joining");
    store->set(prefix + "current", instance);
    for (int32_t peer = 1; peer < world_size; ++peer) {
      peers.push_back(instance + "/join/" + std::to_string(peer));
    }
  } else {
    // Old generations may remain in a shared TCPStore. Only join an open
    // generation once, even if a previous attempt timed out on this rank.
    for (;;) {
      TORCH_CHECK(!expired(),
                  "Timed out joining MUSA group ",
                  group_name,
                  ", rank=",
                  rank);
      instance = store->get_to_str(prefix + "current");
      if (store->get_to_str(instance + "/state") == "joining" &&
          store->add(instance + "/join/" + std::to_string(rank), 1) == 1) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  }

  const auto key = instance + "/state";
  auto state = store->get_to_str(key);
  while (state == "joining") {
    if (expired()) {
      state = store->compareSet(key, "joining", "aborted");
    } else if (rank == 0 && (peers.empty() || store->check(peers))) {
      state = store->compareSet(key, "joining", "ready");
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      state = store->get_to_str(key);
    }
  }
  TORCH_CHECK(state == "ready",
              "MUSA group rendezvous aborted: ",
              instance,
              ", rank=",
              rank);
  return c10::make_intrusive<c10d::PrefixStore>(instance, store);
}

}  // namespace xllm
