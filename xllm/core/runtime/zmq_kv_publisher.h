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

#include <memory>
#include <string>

namespace xllm {

class KVEventPublisher;

// Only the I/O thread touches the ROUTER socket. The borrowed publisher
// must outlive this transport and authorizes subscribers via the BRPC Watch.
class ZmqKVPublisher final {
 public:
  explicit ZmqKVPublisher(KVEventPublisher& kv);
  ~ZmqKVPublisher();

  // The lifecycle owner binds synchronously before registering the Engine.
  // An empty endpoint means bind failed. Stop drains all borrowed callbacks.
  std::string start(const std::string& endpoint);
  void stop();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xllm
