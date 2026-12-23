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

#include "core/util/s3_object_store.h"

#include <brpc/channel.h>
#include <brpc/controller.h>
#include <bthread/rwlock.h>
#include <glog/logging.h>
#include <openssl/evp.h>
#include <openssl/hmac.h>

#include <cstdio>
#include <ctime>
#include <memory>
#include <string>
#include <unordered_map>

#include "core/common/global_flags.h"
#include "nlohmann/json.hpp"

namespace xllm {
namespace {

constexpr char kHexDigits[] = "0123456789abcdef";

std::string to_hex(const unsigned char* data, size_t len) {
  std::string out;
  out.resize(len * 2);
  for (size_t i = 0; i < len; ++i) {
    out[i * 2] = kHexDigits[(data[i] >> 4) & 0x0f];
    out[i * 2 + 1] = kHexDigits[data[i] & 0x0f];
  }
  return out;
}

std::string normalize_prefix(std::string prefix) {
  if (prefix.empty()) {
    return prefix;
  }
  if (prefix.back() != '/') {
    prefix.push_back('/');
  }
  return prefix;
}

std::string trim_trailing_slash(std::string value) {
  while (!value.empty() && value.back() == '/') {
    value.pop_back();
  }
  return value;
}

std::shared_ptr<brpc::Channel> get_oss_channel(const std::string& endpoint) {
  static bthread::RWLock rw_lock;
  static std::unordered_map<std::string, std::shared_ptr<brpc::Channel>>
      channels;

  {
    bthread::RWLockRdGuard rd_guard(rw_lock);
    const auto it = channels.find(endpoint);
    if (it != channels.end()) {
      return it->second;
    }
  }

  bthread::RWLockWrGuard wr_guard(rw_lock);
  const auto it = channels.find(endpoint);
  if (it != channels.end()) {
    return it->second;
  }

  brpc::ChannelOptions options;
  options.protocol = brpc::PROTOCOL_HTTP;
  options.connection_type = brpc::CONNECTION_TYPE_POOLED;
  options.max_retry = 1;
  auto channel = std::make_shared<brpc::Channel>();
  if (channel->Init(endpoint.c_str(), &options) != 0) {
    LOG(ERROR) << "Failed to init OSS channel for " << endpoint;
    return nullptr;
  }
  channels[endpoint] = channel;
  return channel;
}

std::string utc_amz_date(std::string* date_stamp_out) {
  const std::time_t now = std::time(nullptr);
  std::tm tm_buf{};
#if defined(_WIN32)
  gmtime_s(&tm_buf, &now);
#else
  gmtime_r(&now, &tm_buf);
#endif
  char amz_date[32];
  char date_stamp[16];
  std::snprintf(amz_date,
                sizeof(amz_date),
                "%04d%02d%02dT%02d%02d%02dZ",
                tm_buf.tm_year + 1900,
                tm_buf.tm_mon + 1,
                tm_buf.tm_mday,
                tm_buf.tm_hour,
                tm_buf.tm_min,
                tm_buf.tm_sec);
  std::snprintf(date_stamp,
                sizeof(date_stamp),
                "%04d%02d%02d",
                tm_buf.tm_year + 1900,
                tm_buf.tm_mon + 1,
                tm_buf.tm_mday);
  if (date_stamp_out != nullptr) {
    *date_stamp_out = date_stamp;
  }
  return amz_date;
}

}  // namespace

std::optional<OssOutputConfig> parse_oss_output_config(std::string_view json) {
  if (json.empty()) {
    return std::nullopt;
  }
  const nlohmann::json parsed =
      nlohmann::json::parse(json, nullptr, /*allow_exceptions=*/false);
  if (parsed.is_discarded() || !parsed.is_object()) {
    LOG(ERROR) << "Invalid --dit_url_output_oss_config JSON";
    return std::nullopt;
  }

  OssOutputConfig config;
  if (parsed.contains("ak") && parsed["ak"].is_string()) {
    config.ak = parsed["ak"].get<std::string>();
  }
  if (parsed.contains("sk") && parsed["sk"].is_string()) {
    config.sk = parsed["sk"].get<std::string>();
  }
  if (parsed.contains("region") && parsed["region"].is_string()) {
    config.region = parsed["region"].get<std::string>();
  }
  if (parsed.contains("bucket") && parsed["bucket"].is_string()) {
    config.bucket = parsed["bucket"].get<std::string>();
  }
  if (parsed.contains("prefix") && parsed["prefix"].is_string()) {
    config.prefix = normalize_prefix(parsed["prefix"].get<std::string>());
  }
  if (parsed.contains("public_base_url") &&
      parsed["public_base_url"].is_string()) {
    config.public_base_url =
        trim_trailing_slash(parsed["public_base_url"].get<std::string>());
  }
  if (parsed.contains("timeout_ms") &&
      parsed["timeout_ms"].is_number_integer()) {
    config.timeout_ms = parsed["timeout_ms"].get<int32_t>();
  }
  if (!config.valid() || config.timeout_ms <= 0) {
    LOG(ERROR) << "--dit_url_output_oss_config requires non-empty "
                  "ak/sk/region/bucket and "
                  "positive timeout_ms";
    return std::nullopt;
  }
  return config;
}

std::optional<OssOutputConfig> load_oss_output_config() {
  return parse_oss_output_config(FLAGS_dit_url_output_oss_config);
}

S3ObjectStore::S3ObjectStore(OssOutputConfig config)
    : config_(std::move(config)) {}

std::string S3ObjectStore::sha256_hex(std::string_view data) {
  unsigned char hash[EVP_MAX_MD_SIZE];
  unsigned int hash_len = 0;
  EVP_Digest(data.data(), data.size(), hash, &hash_len, EVP_sha256(), nullptr);
  return to_hex(hash, hash_len);
}

std::string S3ObjectStore::hmac_sha256_raw(std::string_view key,
                                           std::string_view data) {
  unsigned char result[EVP_MAX_MD_SIZE];
  unsigned int result_len = 0;
  HMAC(EVP_sha256(),
       key.data(),
       static_cast<int>(key.size()),
       reinterpret_cast<const unsigned char*>(data.data()),
       data.size(),
       result,
       &result_len);
  return std::string(reinterpret_cast<char*>(result), result_len);
}

std::string S3ObjectStore::hmac_sha256_hex(std::string_view key,
                                           std::string_view data) {
  const std::string raw = hmac_sha256_raw(key, data);
  return to_hex(reinterpret_cast<const unsigned char*>(raw.data()), raw.size());
}

std::string S3ObjectStore::uri_encode(std::string_view value,
                                      bool encode_slash) {
  std::string out;
  out.reserve(value.size() * 3);
  for (unsigned char c : value) {
    const bool unreserved = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                            (c >= '0' && c <= '9') || c == '-' || c == '_' ||
                            c == '.' || c == '~' || (!encode_slash && c == '/');
    if (unreserved) {
      out.push_back(static_cast<char>(c));
    } else {
      char buf[4];
      std::snprintf(buf, sizeof(buf), "%%%02X", c);
      out.append(buf);
    }
  }
  return out;
}

std::string S3ObjectStore::build_authorization_header(
    std::string_view access_key,
    std::string_view secret_key,
    std::string_view region,
    std::string_view amz_date,
    std::string_view date_stamp,
    std::string_view canonical_request) {
  const std::string scope =
      std::string(date_stamp) + "/" + std::string(region) + "/s3/aws4_request";
  const std::string string_to_sign = "AWS4-HMAC-SHA256\n" +
                                     std::string(amz_date) + "\n" + scope +
                                     "\n" + sha256_hex(canonical_request);

  std::string signing_key =
      hmac_sha256_raw("AWS4" + std::string(secret_key), date_stamp);
  signing_key = hmac_sha256_raw(signing_key, region);
  signing_key = hmac_sha256_raw(signing_key, "s3");
  signing_key = hmac_sha256_raw(signing_key, "aws4_request");
  const std::string signature = hmac_sha256_hex(signing_key, string_to_sign);

  return "AWS4-HMAC-SHA256 Credential=" + std::string(access_key) + "/" +
         scope +
         ", SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date, " +
         "Signature=" + signature;
}

std::string S3ObjectStore::make_object_key(std::string_view prefix,
                                           std::string_view request_id,
                                           size_t index,
                                           std::string_view extension) {
  return normalize_prefix(std::string(prefix)) + std::string(request_id) + "/" +
         std::to_string(index) + "." + std::string(extension);
}

bool S3ObjectStore::is_safe_request_id(std::string_view request_id) {
  if (request_id.empty() || request_id == "." || request_id == "..") {
    return false;
  }
  return request_id.find('/') == std::string_view::npos &&
         request_id.find('\\') == std::string_view::npos;
}

std::string S3ObjectStore::public_url(std::string_view key) const {
  const std::string encoded_key = uri_encode(key, /*encode_slash=*/false);
  if (!config_.public_base_url.empty()) {
    return config_.public_base_url + "/" + encoded_key;
  }
  return config_.endpoint_url() + "/" +
         uri_encode(config_.bucket, /*encode_slash=*/false) + "/" + encoded_key;
}

Status S3ObjectStore::put_object(std::string_view key,
                                 std::string_view body,
                                 std::string_view content_type) const {
  const std::string host = config_.endpoint_host();
  std::string date_stamp;
  const std::string amz_date = utc_amz_date(&date_stamp);
  const std::string payload_hash = sha256_hex(body);
  const std::string canonical_uri =
      "/" + uri_encode(config_.bucket, /*encode_slash=*/false) + "/" +
      uri_encode(key, /*encode_slash=*/false);
  const std::string canonical_headers =
      "content-type:" + std::string(content_type) + "\n" + "host:" + host +
      "\n" + "x-amz-content-sha256:" + payload_hash + "\n" +
      "x-amz-date:" + amz_date + "\n";
  const std::string signed_headers =
      "content-type;host;x-amz-content-sha256;x-amz-date";
  // SigV4 requires a blank line between CanonicalHeaders and SignedHeaders.
  const std::string canonical_request = "PUT\n" + canonical_uri + "\n\n" +
                                        canonical_headers + "\n" +
                                        signed_headers + "\n" + payload_hash;
  const std::string authorization =
      build_authorization_header(config_.ak,
                                 config_.sk,
                                 config_.region,
                                 amz_date,
                                 date_stamp,
                                 canonical_request);

  const std::string url = config_.endpoint_url() + canonical_uri;
  const std::shared_ptr<brpc::Channel> channel =
      get_oss_channel(config_.endpoint_url());
  if (channel == nullptr) {
    return Status(StatusCode::UNAVAILABLE,
                  "Failed to init OSS channel for " + config_.endpoint_url());
  }

  brpc::Controller cntl;
  cntl.http_request().set_method(brpc::HTTP_METHOD_PUT);
  cntl.http_request().uri() = url;
  cntl.http_request().SetHeader("Host", host);
  cntl.http_request().SetHeader("Content-Type", std::string(content_type));
  cntl.http_request().SetHeader("x-amz-content-sha256", payload_hash);
  cntl.http_request().SetHeader("x-amz-date", amz_date);
  cntl.http_request().SetHeader("Authorization", authorization);
  cntl.request_attachment().append(body.data(), body.size());
  cntl.set_timeout_ms(config_.timeout_ms);

  channel->CallMethod(nullptr, &cntl, nullptr, nullptr, nullptr);
  if (cntl.Failed()) {
    LOG(ERROR) << "OSS PutObject failed url=" << url
               << " error=" << cntl.ErrorText();
    return Status(StatusCode::UNAVAILABLE,
                  "OSS PutObject failed: " + cntl.ErrorText());
  }
  const int32_t status_code = cntl.http_response().status_code();
  if (status_code < 200 || status_code >= 300) {
    LOG(ERROR) << "OSS PutObject HTTP " << status_code << " url=" << url
               << " body=" << cntl.response_attachment().to_string();
    return Status(StatusCode::UNKNOWN,
                  "OSS PutObject HTTP " + std::to_string(status_code) + ": " +
                      cntl.response_attachment().to_string());
  }
  return Status();
}

Status upload_generation_output(std::string_view request_id,
                                size_t index,
                                std::string_view extension,
                                std::string_view content_type,
                                std::string_view body,
                                std::string* url_out) {
  CHECK(url_out != nullptr);
  const std::optional<OssOutputConfig> config = load_oss_output_config();
  if (!config.has_value()) {
    return Status(StatusCode::INVALID_ARGUMENT,
                  "output_type=url requires a valid "
                  "--dit_url_output_oss_config configuration");
  }
  if (!S3ObjectStore::is_safe_request_id(request_id)) {
    return Status(StatusCode::INVALID_ARGUMENT,
                  "request_id is invalid for OSS object key");
  }
  S3ObjectStore store(*config);
  const std::string key = S3ObjectStore::make_object_key(
      config->prefix, request_id, index, extension);
  Status status = store.put_object(key, body, content_type);
  if (!status.ok()) {
    return status;
  }
  *url_out = store.public_url(key);
  return Status();
}

}  // namespace xllm
