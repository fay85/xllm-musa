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

#include <gflags/gflags.h>
#include <gtest/gtest.h>

DECLARE_string(dit_url_output_oss_config);

namespace xllm {
namespace {

TEST(S3ObjectStoreTest, ParsesConfigBuildsUrlAndSigV4) {
  {
    SCOPED_TRACE("parse + default public url");
    const auto config = parse_oss_output_config(
        R"({"ak":"AKIATEST","sk":"secret","region":"cn-north-1",)"
        R"("bucket":"examplebucket","prefix":"xllm_outputs","timeout_ms":5000})");
    ASSERT_TRUE(config.has_value());
    EXPECT_EQ(config->prefix, "xllm_outputs/");
    EXPECT_EQ(config->timeout_ms, 5000);
    S3ObjectStore store(*config);
    EXPECT_EQ(config->endpoint_host(),
              "s3-internal.cn-north-1.jdcloud-oss.com");
    EXPECT_EQ(store.public_url("xllm_outputs/req/0.png"),
              "http://s3-internal.cn-north-1.jdcloud-oss.com/examplebucket/"
              "xllm_outputs/req/0.png");
  }
  {
    SCOPED_TRACE("cdn public_base_url");
    const auto config = parse_oss_output_config(
        R"({"ak":"a","sk":"s","region":"cn-north-1","bucket":"b",)"
        R"("public_base_url":"https://cdn.example.com/media/"})");
    ASSERT_TRUE(config.has_value());
    EXPECT_EQ(S3ObjectStore(*config).public_url("a/b.png"),
              "https://cdn.example.com/media/a/b.png");
  }
  {
    SCOPED_TRACE("encode reserved key chars in default and cdn urls");
    const auto oss_config = parse_oss_output_config(
        R"({"ak":"a","sk":"s","region":"cn-north-1","bucket":"examplebucket"})");
    ASSERT_TRUE(oss_config.has_value());
    const S3ObjectStore oss_store(*oss_config);
    EXPECT_EQ(oss_store.public_url("daily/req/0.png"),
              "http://s3-internal.cn-north-1.jdcloud-oss.com/examplebucket/"
              "daily/req/0.png");
    EXPECT_EQ(oss_store.public_url("daily#1/req/0.png"),
              "http://s3-internal.cn-north-1.jdcloud-oss.com/examplebucket/"
              "daily%231/req/0.png");
    EXPECT_EQ(oss_store.public_url("daily?1/req/0.png"),
              "http://s3-internal.cn-north-1.jdcloud-oss.com/examplebucket/"
              "daily%3F1/req/0.png");

    const auto cdn_config = parse_oss_output_config(
        R"({"ak":"a","sk":"s","region":"cn-north-1","bucket":"b",)"
        R"("public_base_url":"https://cdn.example.com/media"})");
    ASSERT_TRUE(cdn_config.has_value());
    const S3ObjectStore cdn_store(*cdn_config);
    EXPECT_EQ(cdn_store.public_url("daily/req/0.png"),
              "https://cdn.example.com/media/daily/req/0.png");
    EXPECT_EQ(cdn_store.public_url("daily#1/req/0.png"),
              "https://cdn.example.com/media/daily%231/req/0.png");
    EXPECT_EQ(cdn_store.public_url("daily?1/req/0.png"),
              "https://cdn.example.com/media/daily%3F1/req/0.png");
  }
  {
    SCOPED_TRACE("sigv4 empty-body hash + pinned auth");
    const std::string payload_hash = S3ObjectStore::sha256_hex("");
    EXPECT_EQ(
        payload_hash,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    const std::string canonical_request =
        "PUT\n/examplebucket/test.txt\n\n"
        "content-type:text/plain\n"
        "host:s3-internal.cn-north-1.jdcloud-oss.com\n"
        "x-amz-content-sha256:" +
        payload_hash +
        "\n"
        "x-amz-date:20130524T000000Z\n"
        "\n"
        "content-type;host;x-amz-content-sha256;x-amz-date\n" +
        payload_hash;
    const std::string auth = S3ObjectStore::build_authorization_header(
        "AKIDEXAMPLE",
        "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "cn-north-1",
        "20130524T000000Z",
        "20130524",
        canonical_request);
    EXPECT_EQ(
        auth,
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20130524/cn-north-1/"
        "s3/aws4_request, SignedHeaders=content-type;host;"
        "x-amz-content-sha256;x-amz-date, Signature="
        "3b2aa7e57aaae37ae3515765cbd067d506a38633bd3392ca0ce8ac6b32693ba0");
  }
  {
    SCOPED_TRACE("FLAGS_dit_url_output_oss_config");
    FLAGS_dit_url_output_oss_config =
        R"({"ak":"a","sk":"s","region":"cn-north-1","bucket":"b"})";
    ASSERT_TRUE(load_oss_output_config().has_value());
    FLAGS_dit_url_output_oss_config.clear();
    EXPECT_FALSE(load_oss_output_config().has_value());
  }
  {
    SCOPED_TRACE("request_id must stay a single object-key segment");
    EXPECT_TRUE(S3ObjectStore::is_safe_request_id("prague-oss-demo"));
    EXPECT_TRUE(S3ObjectStore::is_safe_request_id("vidgen-abc-123"));
    EXPECT_FALSE(S3ObjectStore::is_safe_request_id(""));
    EXPECT_FALSE(S3ObjectStore::is_safe_request_id("."));
    EXPECT_FALSE(S3ObjectStore::is_safe_request_id(".."));
    EXPECT_FALSE(S3ObjectStore::is_safe_request_id("../other"));
    EXPECT_FALSE(S3ObjectStore::is_safe_request_id("a/b"));
    EXPECT_FALSE(S3ObjectStore::is_safe_request_id("a\\b"));
  }
}

}  // namespace
}  // namespace xllm
