/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <brpc/closure_guard.h>
#include <brpc/details/controller_private_accessor.h>
#include <brpc/policy/baidu_rpc_meta.pb.h>
#include <brpc/policy/baidu_rpc_protocol.h>
#include <brpc/server.h>
#include <brpc/span.h>
#include <bthread/bthread.h>
#include <butil/time.h>
#include <gflags/gflags.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>

#include "core/common/health_check_manager.h"
#include "core/distributed_runtime/comm_channel.h"
#include "core/distributed_runtime/dit_engine.h"
#include "core/distributed_runtime/dit_rpc_body_limit.h"
#include "core/distributed_runtime/shm_channel.h"
#include "core/distributed_runtime/worker_service.h"
#include "core/framework/batch/dit_batch.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/request/dit_request.h"
#include "core/platform/platform.h"
#include "core/runtime/worker_client.h"

namespace xllm {
namespace {

TEST(CommChannelFailureTest,
     RpcFailureResolvesWithFailureInsteadOfEmptyOutput) {
  auto* closure = new ExecuteModelClosure();
  auto future = closure->promise.getSemiFuture();
  closure->cntl.SetFailed("injected worker disconnect");
  closure->Run();
  EXPECT_FALSE(std::move(future).get().has_value());
  EXPECT_FALSE(HealthCheckManager::instance().is_healthy());
  HealthCheckManager::instance().set_healthy();
}

TEST(CommChannelFailureTest, QwenImageRpcDefaultOnlyAppliesWhileInUse) {
  gflags::FlagSaver restore_flags;
  const auto flag = [] {
    return gflags::GetCommandLineFlagInfoOrDie("max_body_size");
  };
  if (!flag().is_default) {
    GTEST_SKIP() << "Requires the BRPC default";
  }
  const auto original = flag().default_value;
  const auto qwen_default = (Platform::is_mlu() || Platform::is_musa())
                                ? std::to_string(std::max(std::stoull(original),
                                                          128ULL * 1024 * 1024))
                                : original;
  {
    DiTRpcBodyLimit flux("FluxPipeline");
    EXPECT_EQ(flag().current_value, original);
  }
  {
    DiTRpcBodyLimit first("QwenImage21Pipeline");
    {
      DiTRpcBodyLimit second("QwenImage21Pipeline");
      EXPECT_EQ(flag().current_value, qwen_default);
    }
    EXPECT_EQ(flag().current_value, qwen_default);
  }
  EXPECT_EQ(flag().current_value, original);
  EXPECT_EQ(flag().default_value, original);
  EXPECT_TRUE(flag().is_default);
}

TEST(CommChannelFailureTest, QwenImageRpcDefaultPreservesExplicitLimit) {
  gflags::FlagSaver restore_flags;
  ASSERT_FALSE(gflags::SetCommandLineOption("max_body_size", "4096").empty());
  {
    DiTRpcBodyLimit qwen("QwenImage21Pipeline");
    EXPECT_EQ(
        gflags::GetCommandLineFlagInfoOrDie("max_body_size").current_value,
        "4096");
  }
  EXPECT_EQ(gflags::GetCommandLineFlagInfoOrDie("max_body_size").current_value,
            "4096");
}

TEST(CommChannelFailureTest, RpcCapacityIsCapturedAtChannelInitialization) {
  gflags::FlagSaver restore_flags;
  ASSERT_FALSE(gflags::SetCommandLineOption("max_body_size", "4096").empty());
  CommChannel channel;
  ASSERT_TRUE(channel.init_brpc("127.0.0.1:1"));
  const uint64_t initial_limit = channel.forward_input_limit();
  const uint64_t initial_output_limit = channel.forward_output_limit();
  EXPECT_GT(initial_limit, 0);
  EXPECT_LT(initial_limit, 4096);
  EXPECT_GT(initial_output_limit, 0);
  EXPECT_LT(initial_output_limit, 4096);
  ASSERT_FALSE(gflags::SetCommandLineOption("max_body_size", "8192").empty());
  EXPECT_EQ(channel.forward_input_limit(), initial_limit);
  EXPECT_EQ(channel.forward_output_limit(), initial_output_limit);
}

TEST(CommChannelFailureTest, RpcCapacityCoversTracedWireRequests) {
  gflags::FlagSaver restore_flags;
  const std::array<uint64_t, 4> body_limits = {256, 16384, 65536, 1048576};
  for (uint64_t body_limit : body_limits) {
    SCOPED_TRACE(body_limit);
    ASSERT_FALSE(gflags::SetCommandLineOption(
                     "max_body_size", std::to_string(body_limit).c_str())
                     .empty());
    CommChannel channel;
    ASSERT_TRUE(channel.init_brpc("127.0.0.1:1"));
    const uint64_t shm_overhead = sizeof(ControlMetadata) + sizeof(uint64_t);
    ASSERT_GT(channel.forward_input_limit(), shm_overhead);

    // Fill the advertised raw payload budget, then let BRPC produce the real
    // envelope with maximum-width trace and correlation IDs.
    proto::ForwardInput input;
    input.mutable_packed_input()->mutable_payload()->resize(
        channel.forward_input_limit() - shm_overhead);
    butil::IOBuf request_body;
    request_body.append(input.SerializeAsString());
    brpc::Controller controller;
    const uint64_t max_id = std::numeric_limits<uint64_t>::max();
    auto* span = brpc::Span::CreateServerSpan("ExecuteModel",
                                              /*trace_id=*/max_id,
                                              /*span_id=*/max_id,
                                              /*parent_span_id=*/max_id,
                                              butil::gettimeofday_us());
    ASSERT_NE(span, nullptr);
    brpc::ControllerPrivateAccessor(&controller).set_span(span);
    butil::IOBuf wire_request;
    const auto* method =
        proto::DistributeWorker::descriptor()->FindMethodByName("ExecuteModel");
    brpc::policy::PackRpcRequest(&wire_request,
                                 /*socket_message=*/nullptr,
                                 /*correlation_id=*/max_id,
                                 method,
                                 &controller,
                                 request_body,
                                 /*auth=*/nullptr);
    ASSERT_FALSE(controller.Failed()) << controller.ErrorText();
    // PRPC's fixed header is outside the body-size limit.
    constexpr uint64_t kPrpcHeaderSize = 12;
    ASSERT_GE(wire_request.size(), kPrpcHeaderSize);
    EXPECT_LE(wire_request.size() - kPrpcHeaderSize, body_limit);

    // Verify advertised forward_output_limit fits a real DiT ForwardOutput
    // response plus maximum-width RpcMeta within BRPC's body_limit.
    const uint64_t output_limit = channel.forward_output_limit();
    ASSERT_GT(output_limit, 0u);
    proto::ForwardOutput output;
    output.set_prepared_token(-1);
    auto* dit_out = output.mutable_dit_forward_output();
    dit_out->set_encoded_video(false);
    auto* tensor = dit_out->mutable_tensors()->add_tensors();
    tensor->set_datatype("FP32");
    const int64_t num_floats =
        static_cast<int64_t>(output_limit / sizeof(float));
    tensor->add_shape(1);
    tensor->add_shape(4);
    tensor->add_shape(1);
    tensor->add_shape(std::max<int64_t>(1, num_floats / 4));
    tensor->mutable_contents()->mutable_fp32_contents()->Resize(num_floats,
                                                                0.0f);
    brpc::policy::RpcMeta resp_meta;
    resp_meta.mutable_response()->set_error_code(0);
    resp_meta.set_correlation_id(std::numeric_limits<int64_t>::min());
    resp_meta.set_compress_type(brpc::COMPRESS_TYPE_NONE);
    EXPECT_LE(resp_meta.ByteSizeLong() + output.ByteSizeLong(), body_limit);
  }
}

TEST(CommChannelFailureTest, RpcCapacityIsZeroWhenEnvelopeCannotFit) {
  gflags::FlagSaver restore_flags;
  ASSERT_FALSE(gflags::SetCommandLineOption("max_body_size", "1").empty());
  CommChannel channel;
  ASSERT_TRUE(channel.init_brpc("127.0.0.1:1"));
  EXPECT_EQ(channel.forward_input_limit(), 0);
  EXPECT_EQ(channel.forward_output_limit(), 0);
}

TEST(CommChannelFailureTest, ShmWriteFailureCancelsGroupWithoutRpcFallback) {
  runtime::Options options;
  options.enable_shm(true).input_shm_size(4096).output_shm_size(4096);
  // Give this channel a unique SHM namespace and attach before it is created.
  // The creator unlinks the name when it releases its exclusive lock. The
  // port must fit in 16 bits because the channel parses host:port.
  const std::string port = std::to_string(20000 + (getpid() % 20000));
  options.master_node_addr("127.0.0.1:" + port);
  const std::string name =
      ForwardSharedMemoryManager::create_unique_name("xllm_" + port,
                                                     /*dp_group=*/0,
                                                     ForwardType::RAW_INPUT,
                                                     /*rank=*/0);
  bool creator = false;
  ForwardSharedMemoryManager peer(name, 4096, creator, ForwardType::RAW_INPUT);
  ShmChannel channel(/*dp_group=*/0, /*rank=*/0, /*is_driver=*/true, options);
  EXPECT_GT(channel.forward_output_limit(), 0u);
  EXPECT_LT(channel.forward_output_limit(), 4096u);
  ForwardInput input;
  input.token_ids = torch::zeros({8192}, torch::kInt32);
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  // No RPC stub is initialized: this must finish locally, not try a fallback.
  channel.execute_model_async(input, promise);
  EXPECT_FALSE(std::move(future).get().has_value());
  EXPECT_TRUE(peer.cancelled());
  EXPECT_FALSE(HealthCheckManager::instance().is_healthy());
  HealthCheckManager::instance().set_healthy();
}

TEST(CommChannelFailureTest, IdleWorkerShutdownLeavesShmGroupActive) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  ASSERT_EXIT(
      {
        const std::string prefix =
            "xllm_idle_worker_" + std::to_string(getpid());
        bool creator = false;
        {
          ForwardSharedMemoryManager peer(
              prefix + "_input", 4096, creator, ForwardType::RAW_INPUT);
          {
            WorkerService service(runtime::Options{},
                                  torch::Device(Platform::type_torch(), 0));
            service.create_polling_shm_thread(
                std::make_unique<ForwardSharedMemoryManager>(
                    prefix + "_input", 4096, creator, ForwardType::RAW_INPUT),
                std::make_unique<ForwardSharedMemoryManager>(
                    prefix + "_output",
                    4096,
                    creator,
                    ForwardType::RAW_OUTPUT));
            alarm(/*seconds=*/10);
          }
          ASSERT_FALSE(peer.cancelled());
        }
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0),
      "");
}

class FixedInputLimitDiTWorker final : public WorkerClient {
 public:
  FixedInputLimitDiTWorker(uint64_t input_limit, bool is_driver)
      : input_limit_(input_limit), is_driver_(is_driver) {}

  uint64_t forward_input_limit() const override { return input_limit_; }

  folly::SemiFuture<std::optional<RawForwardOutput>> step_remote_async(
      const ForwardInput& inputs) override {
    dispatch_count_.fetch_add(1, std::memory_order_relaxed);
    RawForwardOutput out;
    if (is_driver_) {
      const int32_t batch_size =
          inputs.input_params.dit_forward_input.has_value()
              ? std::max<int32_t>(
                    1, inputs.input_params.dit_forward_input->batch_size)
              : 1;
      for (int32_t idx = 0; idx < batch_size; ++idx) {
        out.dit_forward_output.tensors.push_back(
            torch::zeros({1, 4, 2, 2}, torch::kFloat32));
      }
    }
    return folly::makeSemiFuture<std::optional<RawForwardOutput>>(
        std::move(out));
  }

  int32_t dispatch_count() const {
    return dispatch_count_.load(std::memory_order_relaxed);
  }

 private:
  uint64_t input_limit_;
  bool is_driver_;
  std::atomic<int32_t> dispatch_count_{0};
};

class TestDiTEngine final : public DiTEngine {
 public:
  explicit TestDiTEngine(
      std::vector<std::shared_ptr<WorkerClient>> worker_clients)
      : DiTEngine(std::move(worker_clients)) {}
};

TEST(CommChannelFailureTest, DiTEngineRejectsOversizedForwardInputAndRecovers) {
  auto rank0 = std::make_shared<FixedInputLimitDiTWorker>(
      /*input_limit=*/65536, /*is_driver=*/true);
  auto rank1 = std::make_shared<FixedInputLimitDiTWorker>(
      /*input_limit=*/8192, /*is_driver=*/false);
  TestDiTEngine engine({rank0, rank1});
  EXPECT_EQ(engine.forward_input_limit(), 8192u);

  auto make_request = [](const std::string& id,
                         std::string prompt,
                         int64_t cond_side = 0) {
    DiTInputParams input;
    input.prompt = std::move(prompt);
    if (cond_side > 0) {
      input.media_sources.add(
          "image_0",
          "image",
          torch::zeros({4, cond_side, cond_side}, torch::dtype(torch::kUInt8)));
    }
    DiTGenerationParams gen;
    gen.width = 2;
    gen.height = 2;
    DiTRequestState state(
        std::move(input),
        std::move(gen),
        [](const DiTRequestOutput&) { return true; },
        nullptr,
        DiTRequestKind::kImage);
    return std::make_shared<DiTRequest>(id, "x-req", "time", std::move(state));
  };

  // Oversized I2I condition tensor (> min rank limit 8192 B) is rejected
  // before dispatching to any worker rank.
  auto oversized_req = make_request("oversized-i2i", "a red cube", /*side=*/64);
  std::vector<DiTBatch> oversized_batches(1);
  oversized_batches[0].add(oversized_req);
  const DiTForwardOutput rejected = engine.step(oversized_batches);
  ASSERT_TRUE(rejected.error_status.has_value());
  EXPECT_EQ(rejected.error_status->code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(rejected.error_status->reason(), FailureReason::INVALID_PARAMETER);
  EXPECT_EQ(rank0->dispatch_count(), 0);
  EXPECT_EQ(rank1->dispatch_count(), 0);
  const DiTRequestOutput rejected_resp = oversized_req->generate_output();
  ASSERT_TRUE(rejected_resp.status.has_value());
  EXPECT_EQ(rejected_resp.status->code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_TRUE(rejected_resp.outputs.empty());

  // The same DiTEngine instance immediately serves a subsequent valid request.
  auto valid_req = make_request("valid-t2i", "a red cube");
  std::vector<DiTBatch> valid_batches(1);
  valid_batches[0].add(valid_req);
  const DiTForwardOutput ok_out = engine.step(valid_batches);
  EXPECT_FALSE(ok_out.error_status.has_value());
  EXPECT_EQ(rank0->dispatch_count(), 1);
  EXPECT_EQ(rank1->dispatch_count(), 1);
  const DiTRequestOutput ok_resp = valid_req->generate_output();
  ASSERT_TRUE(ok_resp.status.has_value());
  ASSERT_TRUE(ok_resp.status->ok()) << ok_resp.status->message();
  ASSERT_EQ(ok_resp.outputs.size(), 1u);
  EXPECT_FALSE(ok_resp.outputs[0].image.empty());

  // Multi-request batch exceeding input_limit splits into single-request
  // sub-batches: individually valid requests succeed without being rejected,
  // while an individually oversized peer still gets RESOURCE_EXHAUSTED.
  auto mid_req_a = make_request("mid-a", "a red cube", /*side=*/32);
  auto mid_req_b = make_request("mid-b", "a red cube", /*side=*/32);
  std::vector<DiTBatch> split_batches(1);
  split_batches[0].add(mid_req_a);
  split_batches[0].add(mid_req_b);
  engine.step(split_batches);
  EXPECT_EQ(rank0->dispatch_count(), 3);
  EXPECT_EQ(rank1->dispatch_count(), 3);
  for (const auto& req : {mid_req_a, mid_req_b}) {
    const DiTRequestOutput resp = req->generate_output();
    ASSERT_TRUE(resp.status.has_value());
    ASSERT_TRUE(resp.status->ok()) << resp.status->message();
    ASSERT_EQ(resp.outputs.size(), 1u);
  }

  auto valid_peer = make_request("valid-peer", "a red cube");
  auto huge_peer = make_request("huge-peer", std::string(9000, 'x'));
  std::vector<DiTBatch> mixed_batches(1);
  mixed_batches[0].add(valid_peer);
  mixed_batches[0].add(huge_peer);
  engine.step(mixed_batches);
  EXPECT_EQ(rank0->dispatch_count(), 4);
  EXPECT_EQ(rank1->dispatch_count(), 4);
  const DiTRequestOutput valid_peer_resp = valid_peer->generate_output();
  ASSERT_TRUE(valid_peer_resp.status.has_value());
  ASSERT_TRUE(valid_peer_resp.status->ok())
      << valid_peer_resp.status->message();
  const DiTRequestOutput huge_peer_resp = huge_peer->generate_output();
  ASSERT_TRUE(huge_peer_resp.status.has_value());
  EXPECT_EQ(huge_peer_resp.status->code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(huge_peer_resp.status->reason(), FailureReason::INVALID_PARAMETER);
}

}  // namespace
}  // namespace xllm
