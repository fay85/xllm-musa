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

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "core/common/types.h"

namespace xllm {

struct OssOutputConfig {
  std::string ak;
  std::string sk;
  std::string region;
  std::string bucket;
  std::string prefix;
  std::string public_base_url;
  int32_t timeout_ms = 10000;

  bool valid() const {
    return !ak.empty() && !sk.empty() && !region.empty() && !bucket.empty();
  }

  // Path-style JDCloud internal endpoint:
  // http://s3-internal.{region}.jdcloud-oss.com/{bucket}/{key}
  std::string endpoint_host() const {
    return "s3-internal." + region + ".jdcloud-oss.com";
  }

  std::string endpoint_url() const { return "http://" + endpoint_host(); }
};

// Parses `--dit_url_output_oss_config` JSON. Returns nullopt when empty or
// invalid JSON.
std::optional<OssOutputConfig> parse_oss_output_config(std::string_view json);

// Loads and validates --dit_url_output_oss_config. Returns nullopt when
// unset/invalid.
std::optional<OssOutputConfig> load_oss_output_config();

class S3ObjectStore final {
 public:
  explicit S3ObjectStore(OssOutputConfig config);

  Status put_object(std::string_view key,
                    std::string_view body,
                    std::string_view content_type) const;

  std::string public_url(std::string_view key) const;

  // Builds `{prefix}{request_id}/{index}.{ext}` with normalized prefix.
  static std::string make_object_key(std::string_view prefix,
                                     std::string_view request_id,
                                     size_t index,
                                     std::string_view extension);

  // request_id is a single object-key segment: no empty, '.', '..', '/' or '\'.
  static bool is_safe_request_id(std::string_view request_id);

  // Exposed for unit tests (AWS SigV4 Authorization header value).
  static std::string build_authorization_header(
      std::string_view access_key,
      std::string_view secret_key,
      std::string_view region,
      std::string_view amz_date,
      std::string_view date_stamp,
      std::string_view canonical_request);

  static std::string sha256_hex(std::string_view data);
  static std::string hmac_sha256_hex(std::string_view key,
                                     std::string_view data);
  static std::string hmac_sha256_raw(std::string_view key,
                                     std::string_view data);
  static std::string uri_encode(std::string_view value, bool encode_slash);

 private:
  OssOutputConfig config_;
};

// Upload media bytes and return a public URL. Requires valid
// --dit_url_output_oss_config.
Status upload_generation_output(std::string_view request_id,
                                size_t index,
                                std::string_view extension,
                                std::string_view content_type,
                                std::string_view body,
                                std::string* url_out);

}  // namespace xllm
