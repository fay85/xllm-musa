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

#include "core/distributed_runtime/disagg_pd_service_impl.h"

#include <brpc/closure_guard.h>
#include <brpc/server.h>
#include <gtest/gtest.h>

#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/common/macros.h"
#include "core/common/metrics.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/constraint/builtin_json_machine.h"
#include "core/framework/constraint/xgrammar_machine.h"
#include "core/scheduler/disagg_pd_scheduler.h"
#include "core/scheduler/perf_model.h"
#include "core/util/scope_guard.h"
#include "distributed_runtime/engine.h"
#include "framework/block/block_manager_pool.h"
#include "framework/model/model_args.h"
#include "framework/tokenizer/tokenizer.h"
#include "tests/core/common/etcd_registry_fixture.h"
#include "xservice.pb.h"

namespace xllm {
namespace {

class FakeTokenizer final : public Tokenizer {
 public:
  // A zero vocabulary makes JsonObjectGrammar::create_from_tokenizer fail
  // deterministically ("requires a non-empty tokenizer vocabulary").
  explicit FakeTokenizer(size_t vocab_size = 14) : vocab_size_(vocab_size) {}

  bool encode(const std::string_view& text,
              std::vector<int32_t>* ids,
              bool /*add_special_tokens*/) const override {
    if (vocab_size_ == 0) {
      return false;
    }
    ids->clear();
    for (const char c : text) {
      ids->push_back(static_cast<int32_t>(static_cast<unsigned char>(c)) %
                     static_cast<int32_t>(vocab_size_));
    }
    return true;
  }

  std::string decode(const Slice<int32_t>& ids,
                     bool /*skip_special_tokens*/) const override {
    std::string text;
    for (int32_t id : ids) {
      text += std::to_string(id);
    }
    return text;
  }

  std::optional<int32_t> token_to_id(
      const std::string_view& /*token*/) const override {
    NOT_IMPLEMENTED();
  }

  size_t vocab_size() const override { return vocab_size_; }

  std::string id_to_token(int32_t id) const override {
    static const std::vector<std::string> pieces = {"{",
                                                    "}",
                                                    "A",
                                                    "B",
                                                    "stop",
                                                    "",
                                                    "yes",
                                                    "",
                                                    "x",
                                                    "<",
                                                    "/",
                                                    "think",
                                                    ">",
                                                    "\n"};
    return id >= 0 && id < static_cast<int32_t>(pieces.size()) ? pieces[id]
                                                               : "";
  }

  bool get_constraint_vocab(std::vector<std::string>* pieces) const override {
    if (vocab_size_ == 0) {
      return false;
    }
    *pieces = {"{",
               "}",
               "A",
               "B",
               "stop",
               "",
               "yes",
               "",
               "x",
               "<",
               "/",
               "think",
               ">",
               "\n"};
    return true;
  }

  std::unique_ptr<Tokenizer> clone() const override {
    return std::make_unique<FakeTokenizer>(vocab_size_);
  }

 private:
  size_t vocab_size_;
};

// Minimal engine for the decode admission path: the failure classes under
// test return before any forward or tokenizer access, so every override is
// either a small stub or unreachable.
class FakeEngine final : public Engine {
 public:
  FakeEngine(int32_t num_blocks, int32_t block_size)
      : FakeEngine(make_flat_pool_options(num_blocks, block_size)) {}

  explicit FakeEngine(const BlockManagerPool::Options& options) {
    model_args_.n_layers(1)
        .vocab_size(128)
        .hidden_size(8)
        .intermediate_size(16)
        .n_heads(2)
        .n_kv_heads(1);
    tokenizer_ = std::make_unique<FakeTokenizer>();
    model_args_.vocab_size(14).eos_token_id(4);
    block_manager_ = std::make_unique<BlockManagerPool>(options);
  }

  // Replace the tokenizer after construction so a test can drive the
  // deterministic grammar-initialization failure path.
  void set_tokenizer(std::unique_ptr<Tokenizer> tokenizer) {
    tokenizer_ = std::move(tokenizer);
  }

  ForwardOutput step(std::vector<Batch>& /*batch*/) override {
    NOT_IMPLEMENTED();
  }

  void update_last_step_result(std::vector<Batch>& /*batch*/) override {
    NOT_IMPLEMENTED();
  }

  const Tokenizer* tokenizer() const override { return tokenizer_.get(); }

  BlockManagerPool* block_manager_pool() const override {
    return block_manager_.get();
  }

  const ModelArgs& model_args() const override { return model_args_; }

  const TokenizerArgs& tokenizer_args() const override {
    static const TokenizerArgs args;
    return args;
  }

  std::vector<int64_t> get_active_activation_memory() const override {
    return {0};
  }

  bool init() override { return true; }

  bool link_cluster(const std::vector<uint64_t>& /*cluster_ids*/,
                    const std::vector<std::string>& /*addrs*/,
                    const std::vector<uint16_t>& /*ports*/,
                    int32_t /*src_dp_size*/,
                    int32_t /*src_kv_split_size*/) override {
    return true;
  }

  int unlink_cluster_calls = 0;

  bool unlink_cluster(const std::vector<uint64_t>& /*cluster_ids*/,
                      const std::vector<std::string>& /*addrs*/,
                      const std::vector<uint16_t>& /*ports*/,
                      int32_t /*src_dp_size*/,
                      int32_t /*src_kv_split_size*/) override {
    ++unlink_cluster_calls;
    return true;
  }

  bool pull_kv_blocks(int32_t /*src_dp_size*/,
                      int32_t /*src_dp_rank*/,
                      const std::vector<uint64_t>& /*src_cluster_ids*/,
                      const std::vector<std::string>& /*src_addrs*/,
                      int32_t /*dst_dp_rank*/,
                      const std::vector<KVTransferMapping>& /*mappings*/,
                      const std::string& rpc_attempt_id) override {
    return true;
  }

 private:
  static BlockManagerPool::Options make_flat_pool_options(int32_t num_blocks,
                                                          int32_t block_size) {
    BlockManagerPool::Options options;
    options.num_blocks(static_cast<uint32_t>(num_blocks))
        .kv_block_size(block_size)
        .enable_prefix_cache(true)
        .enable_disagg_pd(true);
    return options;
  }

  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<BlockManagerPool> block_manager_;
  ModelArgs model_args_;
};

// The service impl's constructor requires an initialized XServiceClient;
// expose the protected no-services constructor without starting the
// dispatch thread or the RPC server.
class TestDisaggPDScheduler final : public DisaggPDScheduler {
 public:
  TestDisaggPDScheduler(Engine* engine, const Options& options)
      : DisaggPDScheduler(engine, options, /*start_services=*/false) {}
};

class TestDisaggPDServiceImpl final : public DisaggPDServiceImpl {
 public:
  using DisaggPDServiceImpl::DisaggPDServiceImpl;
  using DisaggPDServiceImpl::generate_request;
  using DisaggPDServiceImpl::get_json_object_grammar;
};

class GenerationReceiver final : public xllm_service::proto::XllmRpcService {
 public:
  void Generations(google::protobuf::RpcController* /*unused*/,
                   const proto::DisaggStreamGenerations* request,
                   proto::StatusSet* response,
                   google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    received = *request;
    for (int32_t index = 0; index < request->gens_size(); ++index) {
      response->add_all_status()->set_ok(true);
    }
  }

  proto::DisaggStreamGenerations received;
};

// Restores a process-global config field on scope exit, so one test's
// toggles cannot leak into the next case.
template <typename T>
class ScopedConfigValue final {
 public:
  ScopedConfigValue(T& field, T value) : field_(field), previous_(field) {
    field_ = std::move(value);
  }
  ~ScopedConfigValue() { field_ = std::move(previous_); }
  ScopedConfigValue(const ScopedConfigValue&) = delete;
  ScopedConfigValue& operator=(const ScopedConfigValue&) = delete;

 private:
  T& field_;
  T previous_;
};

class ScopedSpeculativeMetricsConfig final {
 public:
  ScopedSpeculativeMetricsConfig()
      : metrics_mode_(
            ServiceConfig::get_instance().per_request_spec_decode_metrics()),
        draft_model_(SpeculativeConfig::get_instance().draft_model()),
        speculative_algorithm_(
            SpeculativeConfig::get_instance().speculative_algorithm()),
        num_spec_tokens_(
            SpeculativeConfig::get_instance().num_speculative_tokens()) {
    ServiceConfig::get_instance().per_request_spec_decode_metrics("detailed");
    SpeculativeConfig::get_instance().draft_model("draft-model");
    SpeculativeConfig::get_instance().speculative_algorithm("MTP");
    SpeculativeConfig::get_instance().num_speculative_tokens(3);
  }

  ~ScopedSpeculativeMetricsConfig() {
    ServiceConfig::get_instance().per_request_spec_decode_metrics(
        metrics_mode_);
    SpeculativeConfig::get_instance().draft_model(draft_model_);
    SpeculativeConfig::get_instance().speculative_algorithm(
        speculative_algorithm_);
    SpeculativeConfig::get_instance().num_speculative_tokens(num_spec_tokens_);
  }

 private:
  std::string metrics_mode_;
  std::string draft_model_;
  std::string speculative_algorithm_;
  int32_t num_spec_tokens_;
};

}  // namespace

namespace {

// The fixture outlives the process-global client, so it serves the registry
// RPCs that init() makes without an external etcd.
test::FakeRegistry& registry_fixture() {
  static test::FakeRegistry registry;
  return registry;
}

class DisaggPDServiceImplTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Construct the fixture in its own statement. In C++17 a call's postfix
    // expression is sequenced before its arguments, so passing
    // registry_fixture().address() directly would build the process-global
    // client first and tear the server down under the client's open streams.
    test::FakeRegistry& registry = registry_fixture();
    // Initialize the process-global client once: the constructor of the
    // service under test LOG(FATAL)s without it. The registry fixture serves
    // the real client's RPCs, and the admission failures under test never
    // exercise the client further.
    static const bool xservice_initialized =
        XServiceClient::get_instance()->init(registry.address(),
                                             "disagg-pd-admission-test");
    ASSERT_TRUE(xservice_initialized);
  }

  static void TearDownTestSuite() {
    // Stop the client's watch and background threads while the registry
    // fixture is still serving; leaving that to static destruction tears the
    // server down under the client.
    XServiceClient::get_instance()->shutdown();
  }
};

TEST_F(DisaggPDServiceImplTest, GroupedKvDistinguishesOversizeFromPressure) {
  // Isolate the prompt's physical boundary from decode growth reservations.
  ScopedConfigValue<int32_t> growth_reserve_guard(
      SchedulerConfig::get_instance().decode_reserved_tokens_per_request(),
      /*value=*/0);
  BlockManagerPool::Options options;
  options.num_blocks(7)
      .kv_block_size(2)
      .swa_block_size(2)
      .sliding_window_size(2)
      .swa_blocks_per_seq(1)
      .enable_prefix_cache(false)
      .enable_disagg_pd(true)
      .instance_is_decode(true);
  options.block_pools()[BlockType::KV] = 7;
  options.block_pools()[BlockType::SWA] = 8;
  FakeEngine engine(options);
  DisaggPDScheduler::Options scheduler_options;
  scheduler_options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, scheduler_options);
  DisaggPDServiceImpl impl(&scheduler, &engine);

  proto::DisaggRequests requests;
  requests.set_prefill_name("test-prefill");
  const auto add_request = [&requests](const char* id, int32_t token_count) {
    proto::DisaggRequest* req = requests.add_reqs();
    req->set_req_id(id);
    req->set_reservation_id(id);
    req->set_n(1);
    req->set_best_of(1);
    req->set_max_tokens(16);
    req->set_max_context_len(64);
    req->set_seq_capacity(64);
    req->mutable_prompt_tokens()->Resize(token_count, /*value=*/1);
  };
  // KV plus SWA; the KV leaf has six usable blocks (12 tokens).
  add_request("oversized", /*token_count=*/13);
  add_request("at-capacity", /*token_count=*/12);
  add_request("temporarily-blocked", /*token_count=*/2);

  proto::DisaggResponses responses;
  impl.decode_recv_new_requests(&requests, &responses);
  ASSERT_EQ(responses.resps_size(), 3);
  EXPECT_EQ(responses.resps(0).status_code(), 413);
  EXPECT_EQ(responses.resps(1).status_code(), 200);
  EXPECT_EQ(responses.resps(2).status_code(), 404);

  const auto& accepted = responses.resps(1);
  ASSERT_EQ(accepted.groups_size(), 2);
  const auto* kv = &accepted.groups(0);
  const auto* swa = &accepted.groups(1);
  if (kv->group_id() == cache_group_id(BlockType::SWA)) {
    std::swap(kv, swa);
  }
  ASSERT_EQ(kv->group_id(), cache_group_id(BlockType::KV));
  ASSERT_EQ(swa->group_id(), cache_group_id(BlockType::SWA));
  ASSERT_EQ(kv->ids_size(), 6);
  ASSERT_EQ(swa->ids_size(), 6);
  constexpr uint64_t kInvalidPage = std::numeric_limits<uint64_t>::max();
  for (int32_t index = 0; index < kv->ids_size(); ++index) {
    EXPECT_NE(kv->ids(index), kInvalidPage);
    EXPECT_EQ(swa->ids(index) == kInvalidPage, index < 5);
  }

  proto::ReleaseReservationRequest release;
  release.set_req_id("at-capacity");
  release.set_reservation_id("at-capacity");
  proto::ReleaseReservationResponse released;
  impl.release_reservation(&release, &released);
  EXPECT_EQ(released.result(), proto::ReleaseReservationResponse::RELEASED);

  // The shorter request is retryable and succeeds once the pressure clears.
  requests.mutable_reqs()->DeleteSubrange(/*start=*/0, /*num=*/2);
  responses.Clear();
  impl.decode_recv_new_requests(&requests, &responses);
  ASSERT_EQ(responses.resps_size(), 1);
  EXPECT_EQ(responses.resps(0).status_code(), 200);
  release.set_req_id("temporarily-blocked");
  release.set_reservation_id("temporarily-blocked");
  impl.release_reservation(&release, &released);
  EXPECT_EQ(released.result(), proto::ReleaseReservationResponse::RELEASED);
}

TEST_F(DisaggPDServiceImplTest, ReasoningGrammarCacheIsKeyedByBudget) {
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/2);
  DisaggPDScheduler::Options scheduler_options;
  scheduler_options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, scheduler_options);
  TestDisaggPDServiceImpl impl(&scheduler, &engine);

  std::string error;
  const auto budget8 = impl.get_json_object_grammar(
      /*reasoning_enabled=*/true, /*budget=*/8, &error);
  ASSERT_NE(budget8, nullptr) << error;
  const auto budget16 = impl.get_json_object_grammar(
      /*reasoning_enabled=*/true, /*budget=*/16, &error);
  ASSERT_NE(budget16, nullptr) << error;
  const auto budget8_again = impl.get_json_object_grammar(
      /*reasoning_enabled=*/true, /*budget=*/8, &error);
  ASSERT_NE(budget8_again, nullptr) << error;

  EXPECT_NE(budget8.get(), budget16.get());
  EXPECT_EQ(budget8.get(), budget8_again.get());
}

TEST_F(DisaggPDServiceImplTest, AutoReceivesBuiltinAndXGrammarConstraints) {
  ScopedConfigValue<std::string> backend_guard(
      ServiceConfig::get_instance().structured_output_backend(), "auto");
  ScopedConfigValue<std::string> capability_guard(
      ServiceConfig::get_instance().xgrammar_unavailable_reason(), "");
  ScopedConfigValue<bool> json_output_guard(
      ServiceConfig::get_instance().enable_json_object_output(),
      /*value=*/true);
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::PREFILL)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  TestDisaggPDServiceImpl impl(&scheduler, &engine);

  proto::DisaggRequest builtin;
  builtin.set_req_id("auto-builtin");
  builtin.set_prompt("prompt");
  builtin.add_prompt_tokens(1);
  builtin.set_n(1);
  builtin.set_best_of(1);
  builtin.set_max_tokens(16);
  builtin.set_max_context_len(64);
  builtin.set_seq_capacity(64);
  builtin.set_eos_token_id(4);
  builtin.set_offline(true);
  builtin.set_json_object(true);
  auto builtin_request = impl.generate_request(builtin).request;
  ASSERT_NE(builtin_request, nullptr);
  EXPECT_NE(dynamic_cast<const BuiltinJsonConstraintMachine*>(
                builtin_request->state().constraint_machine.get()),
            nullptr);

#if defined(USE_XGRAMMAR)
  std::string error;
  auto compiler = XGrammarCompiler::create(*engine.tokenizer(),
                                           engine.model_args(),
                                           /*cache_max_memory_bytes=*/0,
                                           error);
  ASSERT_NE(compiler, nullptr) << error;
  const GrammarSpec response_spec = {GrammarSpec::Type::REGEX, "AB", false};
  GrammarSpec effective_spec;
  ASSERT_NE(compiler->compile_thinking_response(
                response_spec, "</think>", effective_spec, error),
            nullptr)
      << error;

  proto::DisaggRequest xgrammar = builtin;
  xgrammar.set_req_id("auto-xgrammar");
  xgrammar.set_json_object(false);
  xgrammar.set_grammar_type(static_cast<int32_t>(effective_spec.type));
  xgrammar.set_grammar_source(effective_spec.source);
  auto xgrammar_request = impl.generate_request(xgrammar).request;
  ASSERT_NE(xgrammar_request, nullptr);
  auto machine = std::dynamic_pointer_cast<XGrammarConstraintMachine>(
      xgrammar_request->state().constraint_machine);
  ASSERT_NE(machine, nullptr);
  EXPECT_EQ(xgrammar_request->state().xgrammar_spec.type,
            GrammarSpec::Type::EBNF);
  EXPECT_EQ(xgrammar_request->state().xgrammar_spec.source,
            effective_spec.source);

  const std::vector<int32_t> history = {
      8, 9, 10, 11, 12, 13, 2};  // thinking + marker + separator + "A"
  ConstraintState state = machine->replay(history, /*reasoning_phase=*/false);
  ASSERT_TRUE(machine->is_valid(state));
  EXPECT_FALSE(machine->is_complete(state));
  EXPECT_TRUE(machine->can_accept(state, /*token_id=*/3));   // "B"
  EXPECT_FALSE(machine->can_accept(state, /*token_id=*/0));  // "{"
  ASSERT_TRUE(machine->advance(state, /*token_id=*/3, HaltPolicy::RESPECT));
  EXPECT_TRUE(machine->is_complete(state));
#endif
}

TEST_F(DisaggPDServiceImplTest, AutoRejectsXGrammarWhenCapabilityUnavailable) {
  ScopedConfigValue<std::string> backend_guard(
      ServiceConfig::get_instance().structured_output_backend(), "auto");
  ScopedConfigValue<std::string> capability_guard(
      ServiceConfig::get_instance().xgrammar_unavailable_reason(),
      "unsupported native topology");
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::PREFILL)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  TestDisaggPDServiceImpl impl(&scheduler, &engine);

  proto::DisaggRequest request;
  request.set_req_id("auto-unavailable");
  request.set_prompt("prompt");
  request.add_prompt_tokens(1);
  request.set_n(1);
  request.set_best_of(1);
  request.set_max_tokens(16);
  request.set_max_context_len(64);
  request.set_seq_capacity(64);
  request.set_eos_token_id(4);
  request.set_offline(true);
  request.set_grammar_type(static_cast<int32_t>(GrammarSpec::Type::REGEX));
  request.set_grammar_source("A");
  const auto result = impl.generate_request(request);
  EXPECT_EQ(result.request, nullptr);
  EXPECT_EQ(result.status.param(), "grammar_source");
}

TEST_F(DisaggPDServiceImplTest,
       BuiltinJsonFlagMismatchIsPermanentButOriginalDisabledIsUnconstrained) {
  ScopedConfigValue<std::string> backend_guard(
      ServiceConfig::get_instance().structured_output_backend(), "auto");
  ScopedConfigValue<bool> json_output_guard(
      ServiceConfig::get_instance().enable_json_object_output(),
      /*value=*/false);
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::PREFILL)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  TestDisaggPDServiceImpl impl(&scheduler, &engine);

  proto::DisaggRequest migrated;
  migrated.set_req_id("prefill-enabled-decode-disabled");
  migrated.set_prompt("prompt");
  migrated.add_prompt_tokens(1);
  migrated.set_n(1);
  migrated.set_best_of(1);
  migrated.set_max_tokens(16);
  migrated.set_max_context_len(64);
  migrated.set_seq_capacity(64);
  migrated.set_eos_token_id(4);
  migrated.set_offline(true);
  // A true transported flag proves prefill admitted a constrained request.
  migrated.set_json_object(true);
  proto::DisaggRequests requests;
  *requests.add_reqs() = migrated;
  proto::DisaggResponses responses;
  impl.decode_recv_new_requests(&requests, &responses);
  ASSERT_EQ(responses.resps_size(), 1);
  EXPECT_EQ(responses.resps(0).status_code(),
            kDecodeConstraintRejectedStatusCode)
      << "dropping a migrated builtin constraint must be permanently rejected";

  proto::DisaggRequest originally_disabled = migrated;
  originally_disabled.set_req_id("originally-disabled");
  originally_disabled.set_json_object(false);
  auto accepted = impl.generate_request(originally_disabled).request;
  ASSERT_NE(accepted, nullptr);
  EXPECT_EQ(accepted->state().constraint_machine, nullptr);
  EXPECT_FALSE(accepted->state().sampling_param.json_object);
}

TEST_F(DisaggPDServiceImplTest, AdmissionFailureStatusMatchesFailureClass) {
  // 400 (kDecodeInvalidRequestStatusCode) makes the prefill scheduler
  // release the request's KV blocks as unreconcilable; before the fix every
  // nullptr from generate_request with a grammar_source present was reported
  // as 422, so unrelated failures (best_of without prefix cache, invalid VLM
  // metadata) were misdiagnosed as permanent constraint rejections. The
  // status must now follow the actual failure class.
  struct Case final {
    std::string name;
    bool best_of_without_prefix_cache;
    bool with_grammar_source;
    bool xgrammar_backend;
    int32_t expected_status;
    bool with_invalid_query = false;
  };
  const std::vector<Case> cases = {
      {"best_of>1 without prefix cache and a grammar stays a generic error",
       /*best_of_without_prefix_cache=*/true,
       /*with_grammar_source=*/true,
       /*xgrammar_backend=*/false,
       /*expected_status=*/500},
      {"constraint rebuild failure stays permanent",
       /*best_of_without_prefix_cache=*/false,
       /*with_grammar_source=*/true,
       /*xgrammar_backend=*/false,
       /*expected_status=*/kDecodeConstraintRejectedStatusCode},
      {"best_of>1 without prefix cache and no grammar stays a generic error",
       /*best_of_without_prefix_cache=*/true,
       /*with_grammar_source=*/false,
       /*xgrammar_backend=*/false,
       /*expected_status=*/500},
      {"invalid query remains permanent with a forwarded grammar",
       false,
       true,
       false,
       kDecodeInvalidRequestStatusCode,
       true},
      {"invalid query is not reclassified as a generic best_of failure",
       true,
       true,
       false,
       kDecodeInvalidRequestStatusCode,
       true},
  };

  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
    DisaggPDScheduler::Options options;
    options.enable_disagg_pd(true)
        .enable_schedule_overlap(false)
        .instance_role(InstanceRole::PREFILL)
        .max_tokens_per_batch(32)
        .max_seqs_per_batch(4)
        .max_tokens_per_chunk_for_prefill(32)
        .dp_size(1);
    TestDisaggPDScheduler scheduler(&engine, options);
    DisaggPDServiceImpl impl(&scheduler, &engine);

    // The best_of path requires the decode-side prefix cache to be off; the
    // constraint path requires the xgrammar backend to reject the spec (a
    // disabled backend in USE_XGRAMMAR builds, the #else branch otherwise).
    ScopedConfigValue<bool> prefix_cache_guard(
        KVCacheConfig::get_instance().enable_prefix_cache(),
        !c.best_of_without_prefix_cache);
    ScopedConfigValue<std::string> backend_guard(
        ServiceConfig::get_instance().structured_output_backend(),
        c.xgrammar_backend ? "xgrammar" : "builtin");

    proto::DisaggRequests requests;
    proto::DisaggRequest* req = requests.add_reqs();
    req->set_req_id("disagg-pd-admission-failure");
    req->set_prompt("prompt");
    req->set_n(1);
    req->set_best_of(c.best_of_without_prefix_cache ? 2 : 1);
    req->set_max_tokens(16);
    req->set_max_context_len(64);
    req->set_seq_capacity(64);
    req->set_offline(true);
    if (c.with_invalid_query) {
      req->add_logprob_token_ids(-1);
    }
    if (c.with_grammar_source) {
      req->set_grammar_type(
          static_cast<int32_t>(GrammarSpec::Type::JSON_SCHEMA));
      req->set_grammar_source(R"({"type":"object"})");
      req->set_grammar_strict(true);
    }

    proto::DisaggResponses responses;
    impl.decode_recv_new_requests(&requests, &responses);
    ASSERT_EQ(responses.resps_size(), 1);
    EXPECT_EQ(responses.resps(0).req_id(), req->req_id());
    EXPECT_EQ(responses.resps(0).status_code(), c.expected_status);
  }
}

TEST_F(DisaggPDServiceImplTest, RequestOutputCallbacksOutliveService) {
  GenerationReceiver receiver;
  brpc::Server server;
  ASSERT_EQ(server.AddService(&receiver, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);
  const std::string address =
      "127.0.0.1:" + std::to_string(server.listen_address().port);

  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  std::optional<TestDisaggPDServiceImpl> service(
      std::in_place, &scheduler, &engine);

  proto::DisaggRequest wire_request;
  wire_request.set_req_id("retained-decode-output");
  wire_request.set_service_req_id("owning-service-request");
  wire_request.set_source_xservice_addr(address);
  wire_request.set_prompt("prompt");
  wire_request.add_prompt_tokens(1);
  wire_request.set_n(1);
  wire_request.set_best_of(1);
  wire_request.set_max_tokens(16);
  wire_request.set_max_context_len(64);
  wire_request.set_seq_capacity(64);
  auto result = service->generate_request(wire_request);
  ASSERT_TRUE(result.status.ok());
  const auto& request = result.request;
  ASSERT_NE(request, nullptr);

  // Registry teardown retires the RPC service before queued responses drain.
  // Overwrite its retired storage so this regression cannot pass merely
  // because the allocator left the old client pointer intact.
  void* retired_storage = &service.value();
  service.reset();
  std::memset(retired_storage, 0, sizeof(TestDisaggPDServiceImpl));

  RequestOutput output;
  output.request_id = request->request_id();
  output.service_request_id = request->service_request_id();
  output.target_xservice_addr = request->source_xservice_addr();
  EXPECT_TRUE(request->state().output_func(output));
  ASSERT_EQ(receiver.received.gens_size(), 1);
  EXPECT_EQ(receiver.received.gens(0).req_id(), output.request_id);
  EXPECT_EQ(request->state().outputs_func({output, output}),
            std::vector<bool>({true, true}));
  ASSERT_EQ(receiver.received.gens_size(), 2);
  EXPECT_EQ(receiver.received.gens(1).service_req_id(),
            output.service_request_id);
  server.Stop(0);
  server.Join();
}

TEST_F(DisaggPDServiceImplTest, DecodeRecreatesSpeculativeMetricsCollector) {
  const ScopedSpeculativeMetricsConfig config;
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  TestDisaggPDServiceImpl impl(&scheduler, &engine);

  proto::DisaggRequest wire_request;
  wire_request.set_req_id("decode-speculative-metrics");
  wire_request.set_prompt("prompt");
  wire_request.add_prompt_tokens(1);
  wire_request.set_n(1);
  wire_request.set_best_of(1);
  wire_request.set_max_tokens(16);
  wire_request.set_max_context_len(64);
  wire_request.set_seq_capacity(64);
  const auto request = impl.generate_request(wire_request).request;
  ASSERT_NE(request, nullptr);
  ASSERT_NE(request->state().speculative_metrics, nullptr);

  request->state().speculative_metrics->record(
      SpeculativeTokenStats{/*accepted_tokens=*/2,
                            /*proposed_tokens=*/3});
  const auto snapshot = request->speculative_metrics_snapshot();
  ASSERT_TRUE(snapshot.has_value());
  EXPECT_EQ(snapshot->num_spec_tokens, 3);
  EXPECT_EQ(snapshot->acceptance_histogram, std::vector<int64_t>({0, 0, 1, 0}));
  EXPECT_EQ(snapshot->per_step_accepted, std::vector<int64_t>({2}));
  EXPECT_EQ(snapshot->per_step_drafted, std::vector<int64_t>({3}));
  EXPECT_EQ(snapshot->per_step_verified, std::vector<int64_t>({3}));
}

TEST_F(DisaggPDServiceImplTest, DecodePreservesEngineUsagePublishDecision) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  TestDisaggPDServiceImpl impl(&scheduler, &engine);

  proto::DisaggRequest wire_request;
  wire_request.set_req_id("decode-publish-usage");
  wire_request.set_prompt("prompt");
  wire_request.add_prompt_tokens(1);
  wire_request.set_n(1);
  wire_request.set_best_of(1);
  wire_request.set_max_tokens(16);
  wire_request.set_max_context_len(64);
  wire_request.set_seq_capacity(64);
  wire_request.set_publish_usage(true);

  const auto request = impl.generate_request(wire_request).request;
  ASSERT_NE(request, nullptr);
  ASSERT_TRUE(request->state().publish_usage.has_value());
  EXPECT_TRUE(*request->state().publish_usage);
}

TEST_F(DisaggPDServiceImplTest,
       DecodePreservesExplicitUsageSuppressionDecision) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  TestDisaggPDServiceImpl impl(&scheduler, &engine);

  proto::DisaggRequest wire_request;
  wire_request.set_req_id("decode-suppress-usage");
  wire_request.set_prompt("prompt");
  wire_request.add_prompt_tokens(1);
  wire_request.set_n(1);
  wire_request.set_best_of(1);
  wire_request.set_max_tokens(16);
  wire_request.set_max_context_len(64);
  wire_request.set_seq_capacity(64);
  wire_request.set_publish_usage(false);

  const auto request = impl.generate_request(wire_request).request;
  ASSERT_NE(request, nullptr);
  ASSERT_TRUE(request->state().publish_usage.has_value());
  EXPECT_FALSE(*request->state().publish_usage);
}

TEST_F(DisaggPDServiceImplTest,
       DecodeLeavesMissingUsageDecisionForServiceFallback) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  TestDisaggPDServiceImpl impl(&scheduler, &engine);

  proto::DisaggRequest wire_request;
  wire_request.set_req_id("decode-unknown-usage");
  wire_request.set_prompt("prompt");
  wire_request.add_prompt_tokens(1);
  wire_request.set_n(1);
  wire_request.set_best_of(1);
  wire_request.set_max_tokens(16);
  wire_request.set_max_context_len(64);
  wire_request.set_seq_capacity(64);

  const auto request = impl.generate_request(wire_request).request;
  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(request->state().publish_usage.has_value());
}

TEST_F(DisaggPDServiceImplTest, CapabilityMismatchIsPermanentNotRetryable) {
  // A retry on the same decode instance cannot change its capabilities.
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::PREFILL)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1)
      .num_speculative_tokens(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  DisaggPDServiceImpl impl(&scheduler, &engine);

  proto::DisaggRequests requests;
  proto::DisaggRequest* req = requests.add_reqs();
  req->set_req_id("capability-mismatch");
  req->set_prompt("prompt");
  req->set_n(1);
  req->set_best_of(1);
  req->set_max_tokens(1);
  req->set_max_context_len(64);
  req->set_seq_capacity(64);
  req->set_offline(true);
  req->add_logprob_token_ids(1);

  proto::DisaggResponses responses;
  impl.decode_recv_new_requests(&requests, &responses);
  ASSERT_EQ(responses.resps_size(), 1);
  EXPECT_EQ(responses.resps(0).status_code(), kDecodeInvalidRequestStatusCode);
  EXPECT_TRUE(is_permanent_rejection(responses.resps(0).status_code()));
}

}  // namespace
TEST_F(DisaggPDServiceImplTest,
       DeterministicGrammarInitFailureIsPermanentlyRejected) {
  // A migrated json_object request whose builtin grammar fails to build for
  // the local tokenizer is a deterministic failure: the prefill scheduler
  // must see the permanent-rejection status instead of requeueing the
  // request against the same decode instance forever.
  ScopedConfigValue<std::string> backend_guard(
      ServiceConfig::get_instance().structured_output_backend(), "auto");
  ScopedConfigValue<bool> json_output_guard(
      ServiceConfig::get_instance().enable_json_object_output(),
      /*value=*/true);

  // A zero-vocabulary FakeTokenizer makes JsonObjectGrammar::
  // create_from_tokenizer fail deterministically
  // ("requires a non-empty tokenizer vocabulary").
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  engine.set_tokenizer(std::make_unique<FakeTokenizer>(/*vocab_size=*/0));
  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::PREFILL)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  DisaggPDServiceImpl impl(&scheduler, &engine);

  proto::DisaggRequest migrated;
  migrated.set_req_id("deterministic-init-failure");
  migrated.set_prompt("prompt");
  migrated.add_prompt_tokens(1);
  migrated.set_n(1);
  migrated.set_best_of(1);
  migrated.set_max_tokens(16);
  migrated.set_max_context_len(64);
  migrated.set_seq_capacity(64);
  migrated.set_eos_token_id(4);
  migrated.set_offline(true);
  migrated.set_json_object(true);
  proto::DisaggRequests requests;
  *requests.add_reqs() = migrated;
  proto::DisaggResponses responses;
  impl.decode_recv_new_requests(&requests, &responses);
  ASSERT_EQ(responses.resps_size(), 1);
  EXPECT_EQ(responses.resps(0).status_code(),
            kDecodeConstraintRejectedStatusCode)
      << "a deterministic grammar init failure must be a permanent "
         "rejection, not a retryable error";
}

TEST_F(DisaggPDServiceImplTest, ForwardsPrefillIncarnationAcrossRpcBoundary) {
  // Use a small KV pool (5 blocks -> 4 usable blocks after padding block 0) so
  // we also exercise full-KV restart recovery when the departed incarnation
  // fills 100% of Decode's blocks before the watch notification arrives.
  FakeEngine engine(/*num_blocks=*/5, /*block_size=*/2);
  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .kv_cache_transfer_mode("PULL")
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);

  class ReclaimOnScheduleScheduler final : public DisaggPDScheduler {
   public:
    ReclaimOnScheduleScheduler(Engine* engine, const Options& options)
        : DisaggPDScheduler(engine, options, /*start_services=*/false) {}

    bool reclaim_immediately = false;

    bool decode_schedule(std::shared_ptr<Request>& request,
                         const std::string& prefill_instance_name,
                         const std::string& prefill_incarnation_id = {},
                         int64_t prefill_registration_revision = 0) override {
      const bool scheduled =
          DisaggPDScheduler::decode_schedule(request,
                                             prefill_instance_name,
                                             prefill_incarnation_id,
                                             prefill_registration_revision);
      if (scheduled && reclaim_immediately) {
        // Simulate an etcd DELETE callback reclaiming and resetting the
        // request immediately after decode_schedule() publishes it.
        on_prefill_instance_down(prefill_instance_name,
                                 prefill_incarnation_id,
                                 prefill_registration_revision + 1);
      }
      return scheduled;
    }
  };

  ReclaimOnScheduleScheduler scheduler(&engine, options);
  DisaggPDServiceImpl impl(&scheduler, &engine);

  auto make_add_req = [](const std::string& req_id,
                         const std::string& reservation_id,
                         const std::string& prefill_name,
                         const std::string& incarnation_id,
                         int64_t revision,
                         size_t num_tokens = 2) {
    proto::DisaggRequests requests;
    requests.set_prefill_name(prefill_name);
    requests.set_prefill_incarnation_id(incarnation_id);
    requests.set_prefill_registration_revision(revision);
    proto::DisaggRequest* item = requests.add_reqs();
    item->set_req_id(req_id);
    item->set_reservation_id(reservation_id);
    item->set_prompt("prompt");
    for (size_t i = 0; i < num_tokens; ++i) {
      item->add_prompt_tokens(static_cast<int32_t>(i + 1));
    }
    item->set_n(1);
    item->set_best_of(1);
    item->set_max_tokens(16);
    item->set_max_context_len(64);
    item->set_seq_capacity(64);
    return requests;
  };

  // Fill all usable KV blocks (4 blocks of size 2 = 8 tokens; leave room for
  // single-token reserve on idle rank -> 6 tokens uses 3 blocks + 1 reserve
  // block, so a second request from inc-1 gets 404).
  proto::DisaggRequests fill_req = make_add_req("req-fill",
                                                "resv-fill",
                                                "prefill-1",
                                                "inc-1",
                                                /*revision=*/10,
                                                /*num_tokens=*/6);
  proto::DisaggResponses fill_resp;
  impl.decode_recv_new_requests(&fill_req, &fill_resp);
  ASSERT_EQ(fill_resp.resps_size(), 1);
  EXPECT_EQ(fill_resp.resps(0).status_code(), 200);
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks().front(), 3u);

  // Another request from the same inc-1 hits KV capacity (404 RETRY_LATER).
  proto::DisaggRequests over_req = make_add_req("req-over",
                                                "resv-over",
                                                "prefill-1",
                                                "inc-1",
                                                /*revision=*/10,
                                                /*num_tokens=*/4);
  proto::DisaggResponses over_resp;
  impl.decode_recv_new_requests(&over_req, &over_resp);
  ASSERT_EQ(over_resp.resps_size(), 1);
  EXPECT_EQ(over_resp.resps(0).status_code(), 404);

  // Full-KV restart: inc-2 (higher revision=20) arrives directly on
  // AddNewRequests before any watch/LinkInstance notification. Decode must
  // reclaim inc-1's full KV BEFORE try_admit and return 200 immediately.
  proto::DisaggRequests restart_req = make_add_req("req-restart",
                                                   "resv-restart",
                                                   "prefill-1",
                                                   "inc-2",
                                                   /*revision=*/20,
                                                   /*num_tokens=*/6);
  proto::DisaggResponses restart_resp;
  impl.decode_recv_new_requests(&restart_req, &restart_resp);
  ASSERT_EQ(restart_resp.resps_size(), 1);
  EXPECT_EQ(restart_resp.resps(0).status_code(), 200);
  ASSERT_FALSE(restart_resp.resps(0).groups().empty());
  EXPECT_EQ(restart_resp.resps(0).groups(0).ids_size(), 3);

  // LinkInstance with a higher revision=30 reclaims inc-2's waiting KV.
  proto::InstanceClusterInfo link_req;
  link_req.set_instance_name("prefill-1");
  link_req.set_dp_size(1);
  link_req.set_kv_split_size(1);
  link_req.set_incarnation_id("inc-3");
  link_req.set_registration_revision(30);
  proto::Status link_resp;
  impl.link_instance(&link_req, &link_resp);
  EXPECT_TRUE(link_resp.ok());
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks().front(), 0u);

  // Late AddNewRequests carrying stale inc-1 is rejected BEFORE try_admit with
  // 500 and leaks zero blocks.
  proto::DisaggRequests stale_req = make_add_req(
      "req-stale", "resv-stale", "prefill-1", "inc-1", /*revision=*/10);
  proto::DisaggResponses stale_resp;
  impl.decode_recv_new_requests(&stale_req, &stale_resp);
  ASSERT_EQ(stale_resp.resps_size(), 1);
  EXPECT_EQ(stale_resp.resps(0).status_code(), 500);
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks().front(), 0u);

  // Response block snapshot must be built BEFORE decode_schedule() publishes:
  // even if an etcd down callback immediately resets the request inside
  // decode_schedule(), AddNewRequests returns 200 with intact block IDs and
  // zero data race on kv_state().blocks().
  scheduler.reclaim_immediately = true;
  proto::DisaggRequests race_req = make_add_req("req-race",
                                                "resv-race",
                                                "prefill-1",
                                                "inc-3",
                                                /*revision=*/30,
                                                /*num_tokens=*/4);
  proto::DisaggResponses race_resp;
  impl.decode_recv_new_requests(&race_req, &race_resp);
  scheduler.reclaim_immediately = false;
  ASSERT_EQ(race_resp.resps_size(), 1);
  EXPECT_EQ(race_resp.resps(0).status_code(), 200);
  ASSERT_FALSE(race_resp.resps(0).groups().empty());
  EXPECT_EQ(race_resp.resps(0).groups(0).ids_size(), 2);
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks().front(), 0u);

  // Fresh AddNewRequests carrying inc-4 (rev=40) succeeds, and UnlinkInstance
  // carrying inc-4 releases its waiting KV.
  proto::DisaggRequests fresh_req =
      make_add_req("req-4", "resv-4", "prefill-1", "inc-4", /*revision=*/40);
  proto::DisaggResponses fresh_resp;
  impl.decode_recv_new_requests(&fresh_req, &fresh_resp);
  ASSERT_EQ(fresh_resp.resps_size(), 1);
  EXPECT_EQ(fresh_resp.resps(0).status_code(), 200);
  EXPECT_GT(engine.block_manager_pool()->num_used_blocks().front(), 0u);

  link_req.set_incarnation_id("inc-4");
  link_req.set_registration_revision(40);
  proto::Status unlink_resp;
  impl.unlink_instance(&link_req, &unlink_resp);
  EXPECT_TRUE(unlink_resp.ok());
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks().front(), 0u);
  EXPECT_EQ(engine.unlink_cluster_calls, 0);

  // A later handshake must still retire the physical session for inc-3.
  link_req.set_incarnation_id("inc-5");
  link_req.set_registration_revision(50);
  impl.link_instance(&link_req, &link_resp);
  EXPECT_TRUE(link_resp.ok());
  EXPECT_EQ(engine.unlink_cluster_calls, 1);
}

TEST_F(DisaggPDServiceImplTest,
       LinearDecodeRejectsBestOfWhenGlobalPrefixCacheEnabled) {
  ScopedConfigValue<bool> prefix_cache_guard(
      KVCacheConfig::get_instance().enable_prefix_cache(), true);

  BlockManagerPool::Options pool_options;
  pool_options.num_blocks(16)
      .kv_block_size(4)
      .enable_prefix_cache(true)
      .enable_disagg_pd(true)
      .instance_is_decode(true);
  pool_options.block_pools()[BlockType::KV] = 16;
  pool_options.block_pools()[BlockType::LINEAR] = 8;
  FakeEngine engine(pool_options);
  ASSERT_FALSE(engine.block_manager_pool()->options().enable_prefix_cache());

  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  TestDisaggPDServiceImpl impl(&scheduler, &engine);

  proto::DisaggRequest req_best_of_2;
  req_best_of_2.set_req_id("linear-decode-best-of-2");
  req_best_of_2.set_prompt("prompt");
  req_best_of_2.add_prompt_tokens(1);
  req_best_of_2.set_n(1);
  req_best_of_2.set_best_of(2);
  req_best_of_2.set_max_tokens(16);
  req_best_of_2.set_max_context_len(64);
  req_best_of_2.set_seq_capacity(64);
  req_best_of_2.set_offline(true);
  auto rejected = impl.generate_request(req_best_of_2);
  EXPECT_EQ(rejected.request, nullptr);
  EXPECT_FALSE(rejected.status.ok());

  proto::DisaggRequest req_best_of_1 = req_best_of_2;
  req_best_of_1.set_req_id("linear-decode-best-of-1");
  req_best_of_1.set_best_of(1);
  auto accepted = impl.generate_request(req_best_of_1);
  EXPECT_NE(accepted.request, nullptr);
  EXPECT_TRUE(accepted.status.ok());
}

}  // namespace xllm
