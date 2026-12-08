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

#include "image_generation_service_impl.h"

#include <glog/logging.h>

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "butil/base64.h"
#include "common/instance_name.h"
#include "core/util/binary_payload.h"
#include "distributed_runtime/dit_master.h"
#include "framework/request/dit_request_output.h"
#include "framework/request/dit_request_params.h"
#include "mm_service_utils.h"
#include "util/utils.h"
#include "util/uuid.h"

namespace xllm {
namespace {

class FastB64Pool {
 public:
  explicit FastB64Pool(int32_t num_workers) {
    workers_.reserve(static_cast<size_t>(num_workers));
    for (int32_t i = 0; i < num_workers; ++i) {
      workers_.emplace_back([this]() { worker_loop(); });
    }
  }
  ~FastB64Pool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  void parallel_for(int32_t count, const std::function<void(int32_t)>& fn) {
    if (count <= 1) {
      for (int32_t i = 0; i < count; ++i) fn(i);
      return;
    }
    std::lock_guard<std::mutex> call_lock(call_mu_);
    {
      std::lock_guard<std::mutex> lock(mu_);
      fn_ = &fn;
      total_ = count;
      next_.store(0, std::memory_order_relaxed);
      remaining_.store(count, std::memory_order_relaxed);
      ++generation_;
    }
    cv_work_.notify_all();
    run_tasks();
    std::unique_lock<std::mutex> lock(mu_);
    cv_done_.wait(lock, [this]() {
      return remaining_.load(std::memory_order_acquire) == 0;
    });
    fn_ = nullptr;
  }

 private:
  void run_tasks() {
    while (true) {
      const int32_t idx = next_.fetch_add(1, std::memory_order_relaxed);
      if (idx >= total_) break;
      (*fn_)(idx);
      if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lock(mu_);
        cv_done_.notify_one();
      }
    }
  }
  void worker_loop() {
    uint64_t seen = 0;
    while (true) {
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_work_.wait(lock, [this, seen]() {
          return stop_ || generation_ != seen;
        });
        if (stop_) return;
        seen = generation_;
      }
      run_tasks();
    }
  }

  std::mutex call_mu_;
  std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::vector<std::thread> workers_;
  const std::function<void(int32_t)>* fn_ = nullptr;
  int32_t total_ = 0;
  std::atomic<int32_t> next_{0};
  std::atomic<int32_t> remaining_{0};
  uint64_t generation_ = 0;
  bool stop_ = false;
};

FastB64Pool& fast_b64_pool() {
  static FastB64Pool pool(15);
  return pool;
}

bool fast_json_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_FAST_JSON");
    return env == nullptr || std::string_view(env) != "0";
  }();
  return enabled;
}

void base64_encode_range(const uint8_t* src,
                         size_t triplet_begin,
                         size_t triplet_end,
                         char* dst) {
  static constexpr char kB64[65] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const uint8_t* in = src + triplet_begin * 3;
  char* out = dst + triplet_begin * 4;
  const size_t n = triplet_end - triplet_begin;
  for (size_t k = 0; k < n; ++k) {
    const uint32_t v = (static_cast<uint32_t>(in[0]) << 16) |
                       (static_cast<uint32_t>(in[1]) << 8) |
                       static_cast<uint32_t>(in[2]);
    out[0] = kB64[(v >> 18) & 63u];
    out[1] = kB64[(v >> 12) & 63u];
    out[2] = kB64[(v >> 6) & 63u];
    out[3] = kB64[v & 63u];
    in += 3;
    out += 4;
  }
}

void base64_encode_parallel(const uint8_t* src, size_t len, char* dst) {
  static constexpr char kB64[65] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const size_t num_triplets = len / 3;
  const int32_t chunks = (len >= 131072) ? 16 : 1;
  fast_b64_pool().parallel_for(chunks, [&](int32_t c) {
    const size_t t0 = (static_cast<size_t>(c) * num_triplets) / chunks;
    const size_t t1 = (static_cast<size_t>(c + 1) * num_triplets) / chunks;
    if (t1 > t0) {
      base64_encode_range(src, t0, t1, dst);
    }
  });
  const size_t rem = len - num_triplets * 3;
  if (rem > 0) {
    const uint8_t* in = src + num_triplets * 3;
    char* out = dst + num_triplets * 4;
    if (rem == 1) {
      const uint32_t v = static_cast<uint32_t>(in[0]) << 16;
      out[0] = kB64[(v >> 18) & 63u];
      out[1] = kB64[(v >> 12) & 63u];
      out[2] = '=';
      out[3] = '=';
    } else {
      const uint32_t v = (static_cast<uint32_t>(in[0]) << 16) |
                         (static_cast<uint32_t>(in[1]) << 8);
      out[0] = kB64[(v >> 18) & 63u];
      out[1] = kB64[(v >> 12) & 63u];
      out[2] = kB64[(v >> 6) & 63u];
      out[3] = '=';
    }
  }
}

void append_json_escaped(std::string& out, std::string_view s) {
  out.push_back('"');
  for (unsigned char ch : s) {
    switch (ch) {
      case '"':
        out.append("\\\"");
        break;
      case '\\':
        out.append("\\\\");
        break;
      case '\b':
        out.append("\\b");
        break;
      case '\f':
        out.append("\\f");
        break;
      case '\n':
        out.append("\\n");
        break;
      case '\r':
        out.append("\\r");
        break;
      case '\t':
        out.append("\\t");
        break;
      default:
        if (ch < 0x20) {
          static constexpr char kHex[] = "0123456789abcdef";
          out.append("\\u00");
          out.push_back(kHex[(ch >> 4) & 0xF]);
          out.push_back(kHex[ch & 0xF]);
        } else {
          out.push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  out.push_back('"');
}

bool send_result_to_client_brpc(std::shared_ptr<ImageGenerationCall> call,
                                const std::string& request_id,
                                int64_t created_time,
                                const std::string& model,
                                const std::string& output_type,
                                const DiTRequestOutput& req_output) {
  const std::vector<DiTGenerationOutput>& outputs = req_output.outputs;
  const bool use_binary_output = output_type == "binary";

  if (!use_binary_output && fast_json_enabled()) {
    std::string header;
    header.reserve(256);
    header.append("{\"id\":");
    append_json_escaped(header, request_id);
    header.append(",\"object\":\"list\",\"created\":");
    header.append(std::to_string(created_time));
    header.append(",\"model\":");
    append_json_escaped(header, model);
    header.append(",\"output\":{\"results\":[");

    struct ItemParts {
      std::string prefix;
      std::string suffix;
      size_t b64_len = 0;
    };
    std::vector<ItemParts> items(outputs.size());
    size_t total_len = header.size() + 3;  // "]}}"
    for (size_t i = 0; i < outputs.size(); ++i) {
      auto& it = items[i];
      it.prefix = (i == 0) ? "{\"image\":\"" : ",{\"image\":\"";
      it.b64_len = ((outputs[i].image.size() + 2) / 3) * 4;
      it.suffix = "\",\"width\":" + std::to_string(outputs[i].width) +
                  ",\"height\":" + std::to_string(outputs[i].height) +
                  ",\"seed\":" + std::to_string(outputs[i].seed) + "}";
      total_len += it.prefix.size() + it.b64_len + it.suffix.size();
    }

    char* buf = new char[total_len];
    size_t pos = 0;
    std::memcpy(buf + pos, header.data(), header.size());
    pos += header.size();
    for (size_t i = 0; i < outputs.size(); ++i) {
      const auto& it = items[i];
      std::memcpy(buf + pos, it.prefix.data(), it.prefix.size());
      pos += it.prefix.size();
      if (!outputs[i].image.empty()) {
        base64_encode_parallel(
            reinterpret_cast<const uint8_t*>(outputs[i].image.data()),
            outputs[i].image.size(),
            buf + pos);
        pos += it.b64_len;
      }
      std::memcpy(buf + pos, it.suffix.data(), it.suffix.size());
      pos += it.suffix.size();
    }
    static constexpr char kTail[3] = {']', '}', '}'};
    std::memcpy(buf + pos, kTail, 3);
    pos += 3;
    CHECK_EQ(pos, total_len);
    return call->write_raw_json_and_finish(buf, total_len);
  }

  auto& response = call->response();
  auto* proto_output = mm_service_utils::initialize_generation_response(
      response, request_id, created_time, model);
  proto_output->mutable_results()->Reserve(outputs.size());
  std::string image;
  std::string binary_payload;
  if (use_binary_output &&
      !mm_service_utils::reserve_binary_payload(
          outputs,
          [](const DiTGenerationOutput& output) -> std::string_view {
            return output.image;
          },
          binary_payload)) {
    return call->finish_with_error(StatusCode::UNKNOWN,
                                   "Binary image payload size overflow");
  }
  for (const auto& output : outputs) {
    proto::ImageGenData* proto_result = proto_output->add_results();

    if (use_binary_output) {
      mm_service_utils::fill_media_source(output.image,
                                          /*name=*/"image",
                                          /*use_binary=*/true,
                                          *proto_result->mutable_image_source(),
                                          binary_payload);
    } else {
      image.clear();
      butil::Base64Encode(output.image, &image);
      proto_result->set_image(image);
    }
    proto_result->set_width(output.width);
    proto_result->set_height(output.height);
    proto_result->set_seed(output.seed);
  }
  return use_binary_output ? call->write_and_finish(response, binary_payload)
                           : call->write_and_finish(response);
}

}  // namespace

ImageGenerationServiceImpl::ImageGenerationServiceImpl(
    DiTMaster* master,
    const std::vector<std::string>& models)
    : APIServiceImpl(models), master_{master} {
  CHECK(master_ != nullptr);
}

// image_generation_async for brpc
void ImageGenerationServiceImpl::process_async_impl(
    std::shared_ptr<ImageGenerationCall> call) {
  const auto& rpc_request = call->request();
  // check if model is supported
  const auto& model = rpc_request.model();
  if (!models_.contains(model)) {
    call->finish_with_error(StatusCode::UNKNOWN, "Model not supported");
    return;
  }

  // Check if the request is being rate-limited.
  if (master_->get_rate_limiter()->is_limited()) {
    call->finish_with_error(
        StatusCode::RESOURCE_EXHAUSTED,
        "The number of concurrent requests has reached the limit.");
    return;
  }

  // create DiTRequestParams for image generation request
  DiTRequestParams request_params(rpc_request,
                                  call->get_x_request_id(),
                                  call->get_x_request_time(),
                                  BinaryPayload(call->take_request_iobuf()),
                                  master_->preserves_image_alpha());

  auto saved_request_id = request_params.request_id;
  std::string output_type = request_params.output_type;
  // schedule the request
  master_->handle_request(
      std::move(request_params),
      call.get(),
      [call,
       model,
       request_id = std::move(saved_request_id),
       output_type = std::move(output_type),
       created_time = absl::ToUnixSeconds(absl::Now())](
          const DiTRequestOutput& req_output) -> bool {
        if (req_output.status.has_value()) {
          const auto& status = req_output.status.value();
          if (!status.ok()) {
            return call->finish_with_error(status.code(), status.message());
          }
        }

        return send_result_to_client_brpc(
            call, request_id, created_time, model, output_type, req_output);
      });
}

}  // namespace xllm
