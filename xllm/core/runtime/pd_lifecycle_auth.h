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

#include <openssl/crypto.h>
#include <openssl/hmac.h>

#include <cstdlib>
#include <cstring>
#include <string>

namespace xllm {

// Bind external termination proofs to their own domain. An ordinary probe
// cleanup request cannot attest that a remote writer has stopped.
inline std::string pd_termination_signature(const std::string& request) {
  const std::string payload = "pd-probe-termination-v1/" + request;
  const char* key = std::getenv("XLLM_PD_LIFECYCLE_TOKEN");
  if (!key || std::strlen(key) < 32 || std::strlen(key) > 4096) {
    return {};
  }
  unsigned char mac[EVP_MAX_MD_SIZE];
  unsigned int size = 0;
  if (!HMAC(EVP_sha256(),
            key,
            static_cast<int>(std::strlen(key)),
            reinterpret_cast<const unsigned char*>(payload.data()),
            payload.size(),
            mac,
            &size)) {
    return {};
  }
  return {reinterpret_cast<const char*>(mac), size};
}

}  // namespace xllm
