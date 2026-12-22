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

#include <grpcpp/grpcpp.h>

namespace xllm {

// Preserve the etcd client's default token lifetime and endpoint balancing.
inline constexpr int kEtcdAuthTokenTtlSeconds = 300;

inline grpc::ChannelArguments etcd_channel_arguments() {
  grpc::ChannelArguments args;
  args.SetLoadBalancingPolicyName("round_robin");
  // A replacement channel must not inherit the failed transport's backoff.
  args.SetInt(GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL, 1);
  args.SetInt(GRPC_ARG_MAX_RECONNECT_BACKOFF_MS, 1000);
  return args;
}

}  // namespace xllm
