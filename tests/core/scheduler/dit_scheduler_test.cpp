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

#include "core/scheduler/dit_scheduler.h"

#include <gtest/gtest.h>
#include <pybind11/embed.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/metrics.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/dit_model_context.h"
#include "core/framework/dit_model_loader.h"
#include "core/framework/request/dit_request.h"
#include "core/framework/request/dit_request_state.h"
#include "core/framework/request/encode_request.h"
#include "core/runtime/params_utils.h"
#include "core/runtime/py_dit_executor.h"
#include "core/scheduler/encode_scheduler.h"
#include "core/util/scope_guard.h"
#include "models/model_registry.h"
#include "models/py_model_helper.h"

namespace xllm {
namespace {

constexpr auto kWaitTimeout = std::chrono::milliseconds(10000);

class CallbackRecorder final {
 public:
  void Record(const std::string& id) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ids_.emplace_back(id);
    }
    cv_.notify_all();
  }

  bool WaitFor(size_t count) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(
        lock, kWaitTimeout, [this, count] { return ids_.size() >= count; });
  }

  std::vector<std::string> ids() {
    std::lock_guard<std::mutex> lock(mutex_);
    return ids_;
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<std::string> ids_;
};

bool Contains(const std::vector<std::string>& ids, const std::string& id) {
  return std::find(ids.begin(), ids.end(), id) != ids.end();
}

DiTScheduler::Options make_options(int64_t server_idx) {
  DiTScheduler::Options options;
  options.server_idx(server_idx).max_request_per_batch(2);
  return options;
}

std::shared_ptr<DiTRequest> make_request(
    const std::string& request_id,
    int32_t width = 512,
    DiTOutputFunc output = [](const DiTRequestOutput&) { return true; }) {
  DiTGenerationParams generation_params;
  generation_params.width = width;
  DiTRequestState state(DiTInputParams{},
                        std::move(generation_params),
                        std::move(output),
                        DiTOutputsFunc{},
                        DiTRequestKind::kText);
  return std::make_shared<DiTRequest>(
      request_id, "x-request", "time", std::move(state));
}

TEST(DiTSchedulerTest, WaitingTracksQueuesSelectionCancellationAndDestruction) {
  auto* ingress =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"ingress", "433"});
  auto* deferred =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"dit_deferred", "433"});
  auto* waiting = MULTI_GAUGE_scheduler_waiting_requests.get_stats({"433"});
  ASSERT_NE(ingress, nullptr);
  ASSERT_NE(deferred, nullptr);
  ASSERT_NE(waiting, nullptr);

  std::vector<size_t> batch_sizes;
  {
    DiTScheduler scheduler(
        [&batch_sizes](DiTBatch& batch) {
          batch_sizes.push_back(batch.size());
        },
        make_options(433));
    auto first = make_request("first", 512);
    auto second = make_request("second", 256);
    auto third = make_request("third", 128);
    ASSERT_TRUE(scheduler.add_request(first));
    ASSERT_TRUE(scheduler.add_request(second));
    ASSERT_TRUE(scheduler.add_request(third));
    EXPECT_EQ(scheduler.get_waiting_requests_num(), 3u);
    EXPECT_EQ(GAUGE_VALUE(num_waiting_requests), 3);

    scheduler.step(absl::ZeroDuration());
    ASSERT_EQ(batch_sizes.size(), 1u);
    EXPECT_EQ(batch_sizes[0], 1u);
    EXPECT_DOUBLE_EQ(ingress->get_value(), 1.0);
    EXPECT_DOUBLE_EQ(deferred->get_value(), 1.0);
    EXPECT_DOUBLE_EQ(waiting->get_value(), 2.0);

    scheduler.step(absl::ZeroDuration());
    ASSERT_EQ(batch_sizes.size(), 2u);
    EXPECT_EQ(batch_sizes[1], 1u);
    EXPECT_DOUBLE_EQ(ingress->get_value(), 0.0);
    EXPECT_DOUBLE_EQ(deferred->get_value(), 1.0);
    EXPECT_DOUBLE_EQ(waiting->get_value(), 1.0);

    third->set_cancel();
    scheduler.step(absl::ZeroDuration());
    EXPECT_EQ(batch_sizes.size(), 2u);
    EXPECT_DOUBLE_EQ(ingress->get_value(), 0.0);
    EXPECT_DOUBLE_EQ(deferred->get_value(), 0.0);
    EXPECT_DOUBLE_EQ(waiting->get_value(), 0.0);

    auto remaining = make_request("remaining");
    ASSERT_TRUE(scheduler.add_request(remaining));
    EXPECT_EQ(scheduler.get_waiting_requests_num(), 1u);
  }
  EXPECT_DOUBLE_EQ(ingress->get_value(), 0.0);
  EXPECT_DOUBLE_EQ(deferred->get_value(), 0.0);
  EXPECT_DOUBLE_EQ(waiting->get_value(), 0.0);
}

TEST(DiTSchedulerTest, CompatibilityRequiresMatchingGenerationParams) {
  auto first = make_request("first", 512);
  auto same = make_request("same", 512);
  auto other = make_request("other", 256);
  EXPECT_TRUE(DynamicBatchTraits<DiTRequest>::compatible(first, same));
  EXPECT_FALSE(DynamicBatchTraits<DiTRequest>::compatible(first, other));

  // Validated unbatched 2D QwenImage21 tensors become 3D [1, ...] after
  // DiTBatch::prepare_forward_input().
  auto validator =
      ModelRegistry::get_dit_request_validator("QwenImage21Pipeline");
  ASSERT_TRUE(static_cast<bool>(validator));
  DiTInputParams qwen_in;
  qwen_in.tensor_sources.add("prompt_embed",
                             torch::zeros({4, 4096}, torch::kFloat32));
  qwen_in.tensor_sources.add("latent", torch::zeros({4, 64}, torch::kFloat32));
  DiTGenerationParams qwen_gen;
  qwen_gen.width = 32;
  qwen_gen.height = 32;
  qwen_gen.num_inference_steps = 2;
  qwen_gen.num_images_per_prompt = 1;
  qwen_gen.true_cfg_scale = 1.0f;
  qwen_gen.seed = 0;
  Status val_status;
  DiTModelValidationOptions val_opts;
  val_opts.dit_enable_text_encoder = false;
  val_opts.use_python_v2 = true;
  ASSERT_TRUE(validator(qwen_in, qwen_gen, val_opts, val_status))
      << val_status.message();
  auto qwen_req = std::make_shared<DiTRequest>(
      "qwen-batch-shape",
      "x-req",
      "time",
      DiTRequestState(
          std::move(qwen_in),
          qwen_gen,
          [](const DiTRequestOutput&) { return true; },
          nullptr,
          DiTRequestKind::kImage));
  DiTBatch qwen_batch;
  qwen_batch.add(qwen_req);
  DiTForwardInput fwd_in = qwen_batch.prepare_forward_input();
  const auto batched_embed = fwd_in.tensor_sources.get("prompt_embed");
  const auto batched_latent = fwd_in.tensor_sources.get("latent");
  ASSERT_TRUE(batched_embed.has_value());
  ASSERT_TRUE(batched_latent.has_value());
  EXPECT_EQ(batched_embed->sizes(), (torch::IntArrayRef{1, 4, 4096}));
  EXPECT_EQ(batched_latent->sizes(), (torch::IntArrayRef{1, 4, 64}));
}

std::shared_ptr<DiTRequest> make_request(DiTOutputFunc callback) {
  DiTInputParams input;
  input.prompt = "prompt";
  DiTGenerationParams generation;
  generation.height = 2;
  generation.width = 2;
  DiTRequestState state(std::move(input),
                        std::move(generation),
                        std::move(callback),
                        nullptr,
                        DiTRequestKind::kImage);
  return std::make_shared<DiTRequest>(
      "request", "x-request", "time", std::move(state));
}

TEST(DiTResponseMetricsTest, OutputBuildEndsBeforeCallback) {
  DynamicBatchResponseProcessor<DiTRequest> processor(
      /*disable_log_stats=*/true);
  std::promise<void> callback_started;
  auto started = callback_started.get_future();
  std::promise<void> callback_release;
  auto release = callback_release.get_future().share();
  const int64_t output_before =
      HISTOGRAM_dit_output_build_latency_milliseconds.count();
  const double response_before =
      COUNTER_VALUE(responsing_latency_seconds_non_stream);
  auto request = make_request([&](const DiTRequestOutput& output) {
    EXPECT_TRUE(output.status.has_value() && output.status->ok());
    EXPECT_EQ(output.outputs.size(), 1u);
    callback_started.set_value();
    release.wait();
    return true;
  });
  request->handle_forward_output(torch::zeros({1, 3, 2, 2}));
  processor.process_completed_request(request);
  ScopeGuard unblock([&] {
    callback_release.set_value();
    processor.wait_completion();
  });
  ASSERT_EQ(started.wait_for(kWaitTimeout), std::future_status::ready);
  EXPECT_EQ(HISTOGRAM_dit_output_build_latency_milliseconds.count(),
            output_before + 1);
  EXPECT_EQ(COUNTER_VALUE(responsing_latency_seconds_non_stream),
            response_before);
  callback_release.set_value();
  unblock.dismiss();
  processor.wait_completion();
  EXPECT_GT(COUNTER_VALUE(responsing_latency_seconds_non_stream),
            response_before);
}

TEST(DiTResponseMetricsTest, CancelledAndFailedResponsesDoNotBuildOutput) {
  DynamicBatchResponseProcessor<DiTRequest> processor(
      /*disable_log_stats=*/true);
  std::atomic<int32_t> callbacks{0};
  auto request = make_request([&](const DiTRequestOutput& output) {
    EXPECT_TRUE(output.status.has_value() &&
                output.status->code() == StatusCode::CANCELLED);
    ++callbacks;
    return true;
  });
  request->set_cancel();
  const int64_t output_before =
      HISTOGRAM_dit_output_build_latency_milliseconds.count();
  const int64_t e2e_before = HISTOGRAM_end_2_end_latency_milliseconds.count();
  const double response_before =
      COUNTER_VALUE(responsing_latency_seconds_non_stream);
  processor.process_completed_request(request);
  processor.process_failed_request(request,
                                   {StatusCode::CANCELLED, "cancelled"});
  processor.wait_completion();
  EXPECT_EQ(callbacks.load(), 1);
  EXPECT_EQ(HISTOGRAM_dit_output_build_latency_milliseconds.count(),
            output_before);
  EXPECT_EQ(HISTOGRAM_end_2_end_latency_milliseconds.count(), e2e_before);
  EXPECT_EQ(COUNTER_VALUE(responsing_latency_seconds_non_stream),
            response_before);
}

std::shared_ptr<EncodeRequest> make_encode_request(
    int64_t cost,
    EncodeRequest::Callback callback,
    size_t payload_bytes = 0) {
  MMItemVec items;
  if (payload_bytes > 0) {
    items.emplace_back(
        MMType::IMAGE,
        MMDict{{"pixel_values",
                torch::zeros({static_cast<int64_t>(payload_bytes)},
                             torch::kUInt8)}});
  } else {
    items.emplace_back(MMType::IMAGE);
  }
  MMData item(MMType::IMAGE, std::move(items));
  item.items<MMItemVec>().front().mutable_state().mutable_mm_item_index() = 0;
  return std::make_shared<EncodeRequest>(
      EncodeRequestState{
          .item = std::move(item), .request_uid = "encode-req", .cost = cost},
      std::move(callback));
}

TEST(EncodeSchedulerTest, CancelsWithCallbackAndBoundsBatchCost) {
  CallbackRecorder recorder;
  std::vector<size_t> batch_sizes;
  EncodeScheduler::Options options;
  options.max_request_per_batch(4).max_cost_per_batch(8).disable_log_stats(
      true);
  EncodeScheduler scheduler(
      [&batch_sizes](EncodeBatch& batch) {
        batch_sizes.push_back(batch.size());
      },
      options);

  auto noop = [](const EncoderResult& /*unused*/) { return true; };
  auto cancelled_req = make_encode_request(
      /*cost=*/2, [&recorder](const EncoderResult& result) {
        recorder.Record(result.status.code() == StatusCode::CANCELLED
                            ? "cancelled"
                            : "wrong_cancelled_code");
        return true;
      });
  cancelled_req->set_cancel();
  auto req_a = make_encode_request(
      /*cost=*/5, [&recorder](const EncoderResult& /*result*/) {
        recorder.Record("a");
        return true;
      });
  auto req_b = make_encode_request(
      /*cost=*/5, [&recorder](const EncoderResult& /*result*/) {
        recorder.Record("b");
        return true;
      });

  ASSERT_TRUE(scheduler.add_request(cancelled_req));
  ASSERT_TRUE(scheduler.add_request(req_a));
  ASSERT_TRUE(scheduler.add_request(req_b));

  // Cancelled request runs its callback; req_b is deferred by cost budget.
  scheduler.step(absl::ZeroDuration());
  ASSERT_TRUE(recorder.WaitFor(2));
  EXPECT_TRUE(Contains(recorder.ids(), "cancelled"));
  EXPECT_TRUE(Contains(recorder.ids(), "a"));
  ASSERT_EQ(batch_sizes.size(), 1u);
  EXPECT_EQ(batch_sizes[0], 1u);

  // The deferred request runs next.
  scheduler.step(absl::ZeroDuration());
  ASSERT_TRUE(recorder.WaitFor(3));
  EXPECT_TRUE(Contains(recorder.ids(), "b"));
  ASSERT_EQ(batch_sizes.size(), 2u);
  EXPECT_EQ(batch_sizes[1], 1u);

  {
    SCOPED_TRACE("max_bytes_per_batch bounds and runs oversized head alone");
    auto small_a =
        make_encode_request(/*cost=*/1, noop, /*payload_bytes=*/1024);
    auto small_b =
        make_encode_request(/*cost=*/1, noop, /*payload_bytes=*/1024);
    auto oversized =
        make_encode_request(/*cost=*/1, noop, /*payload_bytes=*/4096);
    const uint64_t single_small = small_a->input_bytes();
    EncodeScheduler::Options byte_options;
    byte_options.max_request_per_batch(4)
        .max_bytes_per_batch(single_small + 512)
        .disable_log_stats(true);
    std::vector<size_t> byte_batch_sizes;
    EncodeScheduler byte_scheduler(
        [&byte_batch_sizes](EncodeBatch& batch) {
          byte_batch_sizes.push_back(batch.size());
        },
        byte_options);
    ASSERT_TRUE(byte_scheduler.add_request(small_a));
    ASSERT_TRUE(byte_scheduler.add_request(small_b));
    ASSERT_TRUE(byte_scheduler.add_request(oversized));

    for (int32_t index = 0; index < 3; ++index) {
      byte_scheduler.step(absl::ZeroDuration());
      ASSERT_EQ(byte_batch_sizes.size(), static_cast<size_t>(index + 1));
      EXPECT_EQ(byte_batch_sizes[index], 1u);
    }
  }

  {
    SCOPED_TRACE("event wakeup and max_queue_delay_us coalescing");
    EncodeScheduler::Options coalesce_options;
    coalesce_options.max_request_per_batch(2)
        .max_queue_delay_us(50000)
        .disable_log_stats(true);
    std::vector<size_t> coalesced_sizes;
    EncodeScheduler coalesce_scheduler(
        [&coalesced_sizes](EncodeBatch& batch) {
          coalesced_sizes.push_back(batch.size());
        },
        coalesce_options);

    auto w1 = make_encode_request(/*cost=*/1, noop);
    auto w2 = make_encode_request(/*cost=*/1, noop);
    const auto start = std::chrono::steady_clock::now();
    std::thread producer([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      EXPECT_TRUE(coalesce_scheduler.add_request(w1));
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      EXPECT_TRUE(coalesce_scheduler.add_request(w2));
    });
    coalesce_scheduler.step(absl::Milliseconds(500));
    producer.join();
    const auto elapsed = std::chrono::steady_clock::now() - start;
    ASSERT_EQ(coalesced_sizes.size(), 1u);
    EXPECT_EQ(coalesced_sizes[0], 2u);
    // Woke on arrival and dispatched early once batch filled.
    EXPECT_LT(elapsed, std::chrono::milliseconds(200));
  }
}

PyThreadState* g_python_thread_state = nullptr;

// Reacquire the main-thread GIL before main() returns so static pybind11 types
// (e.g. from torch/torch_npu) can dec_ref safely during process teardown.
class PythonGilRestoreEnvironment final : public ::testing::Environment {
 public:
  void TearDown() override {
    if (g_python_thread_state != nullptr) {
      PyEval_RestoreThread(g_python_thread_state);
      g_python_thread_state = nullptr;
    }
  }
};

[[maybe_unused]] const ::testing::Environment* const kPythonGilRestoreEnv =
    ::testing::AddGlobalTestEnvironment(new PythonGilRestoreEnvironment());

TEST(DiTSchedulerTest,
     PyDiTExecutorPreservesMediaBackendAndRecoversAfterRequestError) {
  namespace py = pybind11;

  std::string temp_template = (std::filesystem::temp_directory_path() /
                               "xllm_py_dit_executor_test_XXXXXX")
                                  .string();
  char* created_dir = mkdtemp(temp_template.data());
  ASSERT_NE(created_dir, nullptr);
  const std::filesystem::path temp_dir(created_dir);
  std::ofstream(temp_dir / "model_index.json")
      << R"({"_class_name": "JoyOV2Pipeline"})";
  ScopeGuard cleanup_dir([&] { std::filesystem::remove_all(temp_dir); });

  const std::string saved_impl = ModelConfig::get_instance().model_impl();
  const std::string saved_media =
      MultimodalConfig::get_instance().media_backend();
  ScopeGuard restore_config([&] {
    ModelConfig::get_instance().model_impl(saved_impl);
    MultimodalConfig::get_instance().media_backend(saved_media);
  });
#if defined(USE_NPU)
  setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0", 0);
#endif
  // Keep this CPU_ONLY test self-contained even when CTest runs without
  // PYTHONPATH or a device runtime installed.
  if (!Py_IsInitialized()) {
    py::initialize_interpreter(/*init_signal_handlers=*/false);
    g_python_thread_state = PyEval_SaveThread();
  }
  std::vector<std::string> inserted_stub_modules;
  ScopeGuard restore_stub_modules([&] {
    if (inserted_stub_modules.empty() || !Py_IsInitialized()) {
      return;
    }
    py::gil_scoped_acquire gil;
    py::dict modules = py::module_::import("sys").attr("modules");
    for (const std::string& name : inserted_stub_modules) {
      modules.attr("pop")(py::str(name), py::none());
    }
  });
  {
    py::gil_scoped_acquire gil;
    py::dict modules = py::module_::import("sys").attr("modules");
    for (const char* pkg_name : {"xllm", "xllm.python"}) {
      if (!modules.contains(py::str(pkg_name))) {
        inserted_stub_modules.emplace_back(pkg_name);
      }
    }
    py::exec(R"(
import sys, types
for pkg_name in ("xllm", "xllm.python"):
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = []
        sys.modules[pkg_name] = pkg
py_pkg = sys.modules["xllm.python"]
if not hasattr(py_pkg, "initialize_runtime"):
    py_pkg.initialize_runtime = lambda *a, **kw: None
)");
  }
  ModelConfig::get_instance().model_impl("python");
  MultimodalConfig::get_instance().media_backend("device");

  DiTModelContext context(
      ParallelArgs(/*rank=*/0, /*world_size=*/1, nullptr),
      {},
      {},
      torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32),
      DiTCacheConfig{},
      "JoyOV2Pipeline");
  PyDiTExecutor executor(context);

  std::string captured_media_backend;
  {
    py::gil_scoped_acquire gil;
    py::dict modules = py::module_::import("sys").attr("modules");
    const py::str mod_name("xllm.python.model_executor.dit_executor");
    py::object saved_module =
        modules.contains(mod_name) ? modules[mod_name] : py::object();
    ScopeGuard restore_module([&] {
      if (saved_module) {
        modules[mod_name] = saved_module;
      } else {
        modules.attr("pop")(mod_name, py::none());
      }
    });
    py::dict ns;
    py::exec(R"(
import sys, types, torch, xllm_dit_runtime
class _FakeResourceExhaustedError(ValueError): pass
_FakeResourceExhaustedError.__name__ = "ResourceExhaustedError"
captured = {}
class _StubExecutor:
    def execute(self, req):
        p = req.prompts[0] if req.prompts else ""
        if p == "bad_prompt": raise xllm_dit_runtime.InvalidRequestError("reserved token in prompt")
        if p == "oversized_mask": raise xllm_dit_runtime.ResourceExhaustedError("mask budget exceeded")
        if p == "nan_output": raise xllm_dit_runtime.NumericalOverflowError("decoded output contains NaN")
        if p == "internal_value_error": raise ValueError("internal SP sequence mismatch")
        if p == "spoofed_name_error": raise _FakeResourceExhaustedError("unrelated same-name error")
        out = xllm_dit_runtime.DiTForwardOutput()
        out.tensors = [torch.zeros((1, 3, 2, 2), dtype=torch.float32)]
        return out
class DiTPipelineExecutor:
    @classmethod
    def create(cls, cfg):
        captured["media_backend"] = cfg.get("media_backend")
        return _StubExecutor()
mod = types.ModuleType("xllm.python.model_executor.dit_executor")
mod.DiTPipelineExecutor = DiTPipelineExecutor
sys.modules["xllm.python.model_executor.dit_executor"] = mod
)",
             ns);
    {
      py::gil_scoped_release release;
      executor.load_model(std::make_unique<DiTModelLoader>(temp_dir.string()));
    }
    captured_media_backend =
        ns["captured"][py::str("media_backend")].cast<std::string>();
  }
  EXPECT_EQ(captured_media_backend, "device");

  // Internal ValueError and unrelated exceptions sharing only __name__ must
  // propagate instead of being converted into request-level errors.
  for (const char* internal_prompt :
       {"internal_value_error", "spoofed_name_error"}) {
    DiTForwardInput internal_input;
    internal_input.batch_size = 1;
    internal_input.prompts = {internal_prompt};
    EXPECT_THROW(executor.forward(internal_input), py::error_already_set);
  }

  std::mutex result_mutex;
  std::condition_variable result_cv;
  std::unordered_map<std::string, DiTRequestOutput> received;
  DiTScheduler::Options scheduler_options;
  scheduler_options.max_request_per_batch(1).disable_log_stats(true).server_idx(
      434);
  DiTScheduler scheduler(
      [&executor](DiTBatch& batch) {
        DiTForwardOutput fwd = executor.forward(batch.prepare_forward_input());
        proto::ForwardOutput pb;
        forward_output_to_proto({},
                                {},
                                {},
                                {},
                                {},
                                {},
                                {},
                                {},
                                -1,
                                {},
                                {},
                                {},
                                fwd,
                                {},
                                {},
                                {},
                                &pb);
        DiTForwardOutput decoded;
        ASSERT_TRUE(
            proto_to_dit_forward_output(pb.dit_forward_output(), decoded));
        batch.process_forward_output(decoded);
      },
      scheduler_options);

  auto submit_and_wait =
      [&](const std::string& prompt) -> std::optional<DiTRequestOutput> {
    DiTInputParams input;
    input.prompt = prompt;
    DiTGenerationParams gen;
    gen.width = 2;
    gen.height = 2;
    DiTRequestState state(
        std::move(input),
        std::move(gen),
        [&, prompt](const DiTRequestOutput& output) {
          {
            std::lock_guard<std::mutex> lock(result_mutex);
            received.emplace(prompt, output);
          }
          result_cv.notify_all();
          return true;
        },
        nullptr,
        DiTRequestKind::kImage);
    auto req =
        std::make_shared<DiTRequest>(prompt, "x-req", "time", std::move(state));
    if (!scheduler.add_request(req)) {
      return std::nullopt;
    }
    scheduler.step(absl::ZeroDuration());
    std::unique_lock<std::mutex> lock(result_mutex);
    if (!result_cv.wait_for(
            lock, kWaitTimeout, [&] { return received.contains(prompt); })) {
      return std::nullopt;
    }
    return received.at(prompt);
  };

  const std::optional<DiTRequestOutput> bad_out = submit_and_wait("bad_prompt");
  ASSERT_TRUE(bad_out.has_value() && bad_out->status.has_value());
  EXPECT_EQ(bad_out->status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_TRUE(bad_out->outputs.empty());

  const std::optional<DiTRequestOutput> mask_out =
      submit_and_wait("oversized_mask");
  ASSERT_TRUE(mask_out.has_value() && mask_out->status.has_value());
  EXPECT_EQ(mask_out->status->code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_TRUE(mask_out->outputs.empty());

  const std::optional<DiTRequestOutput> nan_out = submit_and_wait("nan_output");
  ASSERT_TRUE(nan_out.has_value() && nan_out->status.has_value());
  EXPECT_EQ(nan_out->status->code(), StatusCode::UNKNOWN);
  EXPECT_EQ(nan_out->status->reason(), FailureReason::UNSPECIFIED);
  EXPECT_TRUE(nan_out->outputs.empty());

  const std::optional<DiTRequestOutput> valid_out =
      submit_and_wait("valid_prompt");
  ASSERT_TRUE(valid_out.has_value() && valid_out->status.has_value() &&
              valid_out->status->ok())
      << (valid_out.has_value() && valid_out->status.has_value()
              ? valid_out->status->message()
              : "timed out waiting for valid_prompt");
  ASSERT_EQ(valid_out->outputs.size(), 1u);
  EXPECT_FALSE(valid_out->outputs[0].image.empty());
}

}  // namespace
}  // namespace xllm
