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

#include "core/runtime/encoder_executor.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

#include "core/common/metrics.h"
#include "core/framework/embedding_transfer/encoder_host_cache.h"
#include "core/framework/multimodal/mm_input.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/framework/observability/encoder_trace.h"
#include "core/framework/observability/encoder_trace_contract.h"
#include "core/framework/parallel_state/process_group.h"
#include "processors/processor_cache.h"

namespace xllm {
namespace {

MMDataItem make_item(MMType modality,
                     int32_t offset,
                     const torch::Tensor& mask,
                     uint8_t key) {
  MMDataItem item(modality);
  auto& state = item.mutable_state();
  state.mutable_token_pos() = {offset, static_cast<int32_t>(mask.numel())};
  state.mutable_mm_token_mask() = mask;
  state.mutable_mm_token_num() = mask.sum().item<int32_t>();
  state.mutable_schedule_data().key.data[0] = key;
  return item;
}

ModelInputParams schedule(MMData data, int32_t computed, int32_t query_length) {
  UpdateMMItemScheduleStateVisitor visitor(computed, query_length, 0);
  EXPECT_TRUE(data.foreach (visitor));
  ModelInputParams params;
  params.multimodal.mm_data =
      MMBatchData({MMData(visitor.scheduled_type_, visitor.mm_data_items_)});
  params.execution_batch.num_reqs = 1;
  params.execution_batch.num_tokens = query_length;
  params.execution_batch.num_scheduled_tokens = {query_length};
  params.execution_batch.num_computed_tokens = {computed};
  params.execution_batch.query_start_loc = {0, query_length};
  params.execution_batch.is_prefilling = {1};
  return params;
}

double mm_cache_lookup_count(const char* cache, const char* outcome) {
  return MULTI_COUNTER_mm_cache_lookups_total.get_stats({cache, outcome})
      ->get_value();
}

class MMCacheLookupMetricsTest : public ::testing::Test {
 protected:
  void expect_lookup_counts(double processor_hits,
                            double processor_misses,
                            double encoder_hits,
                            double encoder_misses,
                            int64_t encoder_samples) const {
    EXPECT_EQ(mm_cache_lookup_count(/*cache=*/"processor", /*outcome=*/"hit"),
              processor_hits_ + processor_hits);
    EXPECT_EQ(mm_cache_lookup_count(/*cache=*/"processor", /*outcome=*/"miss"),
              processor_misses_ + processor_misses);
    EXPECT_EQ(mm_cache_lookup_count(/*cache=*/"encoder", /*outcome=*/"hit"),
              encoder_hits_ + encoder_hits);
    EXPECT_EQ(mm_cache_lookup_count(/*cache=*/"encoder", /*outcome=*/"miss"),
              encoder_misses_ + encoder_misses);
    EXPECT_EQ(HISTOGRAM_encoder_cache_hit_rate.count(),
              encoder_samples_ + encoder_samples);
  }

 private:
  // Use deltas because metrics are process-global and other tests update them.
  const double processor_hits_ =
      mm_cache_lookup_count(/*cache=*/"processor", /*outcome=*/"hit");
  const double processor_misses_ =
      mm_cache_lookup_count(/*cache=*/"processor", /*outcome=*/"miss");
  const double encoder_hits_ =
      mm_cache_lookup_count(/*cache=*/"encoder", /*outcome=*/"hit");
  const double encoder_misses_ =
      mm_cache_lookup_count(/*cache=*/"encoder", /*outcome=*/"miss");
  const int64_t encoder_samples_ = HISTOGRAM_encoder_cache_hit_rate.count();
};

TEST_F(MMCacheLookupMetricsTest, CountsProcessorMissAndHit) {
  ProcessorCache cache(/*max_items=*/1);
  MMInputItem input;
  input.type = MMType::IMAGE;
  input.hash_key = XXH3Key{};
  ProcessorCacheLookupVisitor lookup(cache, /*item_count=*/2);

  ASSERT_TRUE(lookup.visit(input));
  ASSERT_EQ(lookup.cache_hits_.size(), 1);
  EXPECT_FALSE(lookup.cache_hits_[0].has_value());
  EXPECT_EQ(lookup.miss_inputs_.size(), 1);
  expect_lookup_counts(/*processor_hits=*/0,
                       /*processor_misses=*/1,
                       /*encoder_hits=*/0,
                       /*encoder_misses=*/0,
                       /*encoder_samples=*/0);

  MMDataItem processed(MMType::IMAGE);
  const torch::Tensor pixels = torch::tensor({{1.0f, 2.0f}});
  processed.add(/*key=*/"pixel_values", pixels);
  cache.insert(input.hash_key.value(), processed);
  ASSERT_TRUE(lookup.visit(input));
  ASSERT_EQ(lookup.cache_hits_.size(), 2);
  ASSERT_TRUE(lookup.cache_hits_[1].has_value());
  EXPECT_TRUE(torch::equal(
      lookup.cache_hits_[1]->get<torch::Tensor>(/*key=*/"pixel_values").value(),
      pixels));
  EXPECT_EQ(lookup.miss_inputs_.size(), 1);
  expect_lookup_counts(/*processor_hits=*/1,
                       /*processor_misses=*/1,
                       /*encoder_hits=*/0,
                       /*encoder_misses=*/0,
                       /*encoder_samples=*/0);
}

TEST_F(MMCacheLookupMetricsTest, SkipsProcessorBypasses) {
  ProcessorCache cache(/*max_items=*/1);
  ProcessorCacheLookupVisitor lookup(cache, /*item_count=*/2);
  MMInputItem unhashed;
  unhashed.type = MMType::IMAGE;
  unhashed.decode_image = torch::zeros({3, 1, 1}, torch::kUInt8);
  ASSERT_TRUE(lookup.visit(unhashed));

  MMInputItem preembedded;
  preembedded.type = MMType::IMAGE;
  preembedded.hash_key = XXH3Key{};
  preembedded.embedding.embedding = torch::tensor({{3.0f, 4.0f}});
  ASSERT_TRUE(lookup.visit(preembedded));

  // Both inputs need processing, but neither performed a cache lookup.
  ASSERT_EQ(lookup.cache_hits_.size(), 2);
  EXPECT_FALSE(lookup.cache_hits_[0].has_value());
  EXPECT_FALSE(lookup.cache_hits_[1].has_value());
  EXPECT_EQ(lookup.miss_inputs_.size(), 2);
  expect_lookup_counts(/*processor_hits=*/0,
                       /*processor_misses=*/0,
                       /*encoder_hits=*/0,
                       /*encoder_misses=*/0,
                       /*encoder_samples=*/0);
}

TEST_F(MMCacheLookupMetricsTest, CountsEncoderHitAndMiss) {
  EncoderCache cache(/*max_size=*/1024);
  EncoderCacheLookupVisitor lookup(&cache);
  MMDataItem item =
      make_item(MMType::IMAGE, /*offset=*/0, torch::tensor({true}), /*key=*/21);
  ASSERT_TRUE(lookup.visit(item));
  EXPECT_FALSE(item.is_embedded());
  expect_lookup_counts(/*processor_hits=*/0,
                       /*processor_misses=*/0,
                       /*encoder_hits=*/0,
                       /*encoder_misses=*/1,
                       /*encoder_samples=*/1);

  const torch::Tensor embedding = torch::tensor({{5.0f, 6.0f}});
  cache.insert_read_only(
      item.state().schedule_data().key, embedding, item.type());
  ASSERT_TRUE(lookup.visit(item));
  EXPECT_TRUE(item.is_embedded());
  EXPECT_TRUE(torch::equal(
      item.get<torch::Tensor>(/*key=*/"image|embedding").value(), embedding));
  expect_lookup_counts(/*processor_hits=*/0,
                       /*processor_misses=*/0,
                       /*encoder_hits=*/1,
                       /*encoder_misses=*/1,
                       /*encoder_samples=*/2);

  ASSERT_TRUE(lookup.visit(item));
  expect_lookup_counts(/*processor_hits=*/0,
                       /*processor_misses=*/0,
                       /*encoder_hits=*/1,
                       /*encoder_misses=*/1,
                       /*encoder_samples=*/2);
}

TEST_F(MMCacheLookupMetricsTest, SkipsPrecomputedEncoderEmbedding) {
  MMDataItem item =
      make_item(MMType::VIDEO, /*offset=*/0, torch::tensor({true}), /*key=*/22);
  const torch::Tensor embedding = torch::tensor({{7.0f, 8.0f}});
  item.add(/*key=*/"video|embedding", embedding);

  auto params = schedule(MMData(MMType::VIDEO, MMItemVec{item}),
                         /*computed=*/0,
                         /*query_length=*/1);
  EncoderExecutor executor(/*max_cache_bytes=*/1024);
  int32_t encoder_calls = 0;
  executor.prepare(params,
                   [&encoder_calls](const ModelInputParams& inputs) -> MMDict {
                     ++encoder_calls;
                     EXPECT_TRUE(inputs.multimodal.mm_data.data().empty());
                     return {};
                   });
  EXPECT_EQ(encoder_calls, 1);
  EXPECT_TRUE(torch::equal(
      params.multimodal.mm_data.get<torch::Tensor>(/*key=*/"video|embedding")
          .value(),
      embedding));
  expect_lookup_counts(/*processor_hits=*/0,
                       /*processor_misses=*/0,
                       /*encoder_hits=*/0,
                       /*encoder_misses=*/0,
                       /*encoder_samples=*/0);
}

TEST_F(MMCacheLookupMetricsTest, DisabledEncoderCacheDoesNotCountLookups) {
  MMDataItem item =
      make_item(MMType::IMAGE, /*offset=*/0, torch::tensor({true}), /*key=*/23);
  const torch::Tensor pixels = torch::tensor({{9.0f, 10.0f}});
  item.add(/*key=*/"pixel_values", pixels);
  auto params = schedule(MMData(MMType::IMAGE, MMItemVec{item}),
                         /*computed=*/0,
                         /*query_length=*/1);
  EncoderExecutor executor(/*max_cache_bytes=*/0);
  int32_t encoder_calls = 0;
  executor.prepare(
      params, [&encoder_calls](const ModelInputParams& inputs) -> MMDict {
        ++encoder_calls;
        const torch::Tensor pixels =
            inputs.multimodal.mm_data.get<torch::Tensor>(/*key=*/"pixel_values")
                .value();
        return {{"image|embedding", std::vector<torch::Tensor>{pixels}}};
      });
  EXPECT_EQ(encoder_calls, 1);
  EXPECT_TRUE(torch::equal(
      params.multimodal.mm_data.get<torch::Tensor>(/*key=*/"image|embedding")
          .value(),
      pixels));
  expect_lookup_counts(/*processor_hits=*/0,
                       /*processor_misses=*/0,
                       /*encoder_hits=*/0,
                       /*encoder_misses=*/0,
                       /*encoder_samples=*/0);
}

TEST(EncoderExecutorTest, SharesHostEmbeddingAcrossReplicas) {
  auto* host_hits =
      MULTI_COUNTER_encoder_cache_items_total.get_stats({"host", "image"});
  auto* rejected =
      MULTI_COUNTER_encoder_cache_fallback_total.get_stats({"shape"});
  const double initial_hits = host_hits->get_value();
  const double initial_rejected = rejected->get_value();
  const std::string name = "encoder-host-test:" + std::to_string(getpid());
  EncoderHostCache writer(name,
                          "test-model",
                          /*local_rank=*/0,
                          /*local_world_size=*/2,
                          /*bytes=*/256 * 1024);
  writer.report_capacity(0, /*owner=*/true, "");
  EXPECT_EQ(bvar::Variable::describe_exposed("encoder_cache_host_used_bytes"),
            "0");
  EncoderHostCache reader(name,
                          "test-model",
                          /*local_rank=*/1,
                          /*local_world_size=*/2,
                          /*bytes=*/0);
  auto item =
      make_item(MMType::IMAGE, /*offset=*/0, torch::tensor({true}), /*key=*/31);
  item.add("pixel_values", torch::ones({1, 2}));
  const MMData request(MMType::IMAGE, MMItemVec{item});
  EncoderExecutor executor(/*max_cache_bytes=*/0, /*single_rank=*/true);
  const auto embedding = torch::full({1, 2}, 3.0);
  auto first = schedule(request, /*computed=*/0, /*query_length=*/1);
  first.multimodal.encoder_host_cache = &writer;
  executor.prepare(first, [&](const ModelInputParams&) -> MMDict {
    return {{"image|embedding", std::vector{embedding}}};
  });
  writer.flush();
  const auto& key = item.state().schedule_data().key;
  reader.insert(key, MMType::IMAGE, torch::zeros_like(embedding));
  reader.flush();
  EXPECT_EQ(bvar::Variable::describe_exposed("encoder_cache_host_used_bytes"),
            "65536");
  EXPECT_EQ(bvar::Variable::describe_exposed("encoder_cache_host_entries"),
            "1");
  EXPECT_FALSE(reader.lookup(key, MMType::VIDEO).defined());
  auto wrong_dim = schedule(request, /*computed=*/0, /*query_length=*/1);
  wrong_dim.multimodal.encoder_host_cache = &reader;
  wrong_dim.multimodal.encoder_embedding_dim = 3;
  bool reencoded = false;
  executor.prepare(wrong_dim, [&](const ModelInputParams&) -> MMDict {
    reencoded = true;
    return {{"image|embedding", std::vector{torch::ones({1, 3})}}};
  });
  EXPECT_TRUE(reencoded);
  EXPECT_EQ(host_hits->get_value(), initial_hits);
  EXPECT_EQ(rejected->get_value(), initial_rejected + 1);

  auto second = schedule(request, /*computed=*/0, /*query_length=*/1);
  second.multimodal.encoder_host_cache = &reader;
  second.multimodal.encoder_embedding_dim = 2;
  executor.prepare(second, [](const ModelInputParams& inputs) -> MMDict {
    EXPECT_TRUE(inputs.multimodal.mm_data.data().empty());
    return {};
  });
  EXPECT_TRUE(torch::equal(
      second.multimodal.mm_data.get<torch::Tensor>("image|embedding").value(),
      embedding));

  EXPECT_EQ(host_hits->get_value(), initial_hits + 1);
  // These keys map to different slots. Wrapping the payload alone evicts key.
  auto* evicted =
      MULTI_COUNTER_encoder_cache_evicted_bytes_total.get_stats({"host"});
  const double released = evicted->get_value();
  const auto large = torch::ones({1, 60000}, torch::kFloat16);
  XXH3Key another = key;
  another.data[0] = 32;
  writer.insert(another, MMType::IMAGE, large);
  another.data[0] = 33;
  writer.insert(another, MMType::IMAGE, large);
  writer.flush();
  EXPECT_EQ(evicted->get_value(), released + 3 * 64 * 1024);
  EXPECT_FALSE(reader.lookup(key, MMType::IMAGE).defined());
  EXPECT_TRUE(torch::equal(reader.lookup(another, MMType::IMAGE), large));

  EncoderHostCache lru(name + "-lru",
                       "test-model",
                       /*local_rank=*/0,
                       /*local_world_size=*/1,
                       /*bytes=*/192 * 1024);
  const auto small = torch::ones({1, 16}, torch::kFloat16);
  XXH3Key first_key = key;
  first_key.data[0] = 40;
  XXH3Key second_key = key;
  second_key.data[0] = 41;
  XXH3Key third_key = key;
  third_key.data[0] = 42;
  lru.insert(first_key, MMType::IMAGE, small);
  lru.insert(second_key, MMType::IMAGE, small);
  lru.flush();
  EXPECT_TRUE(lru.lookup(first_key, MMType::IMAGE).defined());
  lru.insert(third_key, MMType::IMAGE, small);
  lru.flush();
  EXPECT_TRUE(lru.lookup(first_key, MMType::IMAGE).defined());
  EXPECT_FALSE(lru.lookup(second_key, MMType::IMAGE).defined());
  EXPECT_TRUE(lru.lookup(third_key, MMType::IMAGE).defined());
  const auto oversized = torch::ones({1, 65536}, torch::kFloat16);
  lru.insert(second_key, MMType::IMAGE, oversized);
  lru.flush();
  EXPECT_TRUE(lru.lookup(first_key, MMType::IMAGE).defined());
  EXPECT_TRUE(lru.lookup(third_key, MMType::IMAGE).defined());
  for (int32_t i = 0; i < 64; ++i) {
    first_key.data[0] = i;
    lru.insert(first_key, MMType::IMAGE, small);
    lru.flush();
    EXPECT_TRUE(lru.lookup(first_key, MMType::IMAGE).defined());
  }
}

TEST(EncoderExecutorTest, AsyncWriteBackDropsUnderBackpressureAndShutsDown) {
  auto* dropped = MULTI_COUNTER_encoder_cache_operations_total.get_stats(
      {"async_d2h", "dropped_backpressure"});
  const double initial_dropped = dropped->get_value();
  const std::string base = "encoder-async-bp-test:" + std::to_string(getpid());
  const torch::Tensor embedding = torch::full({4, 8}, 2.0f);
  XXH3Key key{};
  key.data[0] = 71;

  {
    EncoderHostCache::WriteBackLimits zero_queue;
    zero_queue.d2h_queue_max_items = 0;
    EncoderHostCache tight(base + "-drop",
                           "test-model",
                           /*local_rank=*/0,
                           /*local_world_size=*/1,
                           /*bytes=*/256 * 1024,
                           zero_queue);
    tight.insert(key, MMType::IMAGE, embedding);
    tight.flush();
    EXPECT_EQ(dropped->get_value(), initial_dropped + 1);
    EXPECT_FALSE(tight.lookup(key, MMType::IMAGE).defined());
  }

  // CPU views must retain only their snapshot, not the caller's storage.
  {
    auto* oversized = MULTI_COUNTER_encoder_cache_operations_total.get_stats(
        {"async_d2h", "oversized"});
    const double initial_oversized = oversized->get_value();
    const torch::Tensor batch_embedding = torch::full({64, 8}, 3.0f);  // 2048 B
    const torch::Tensor slice_view = batch_embedding.split(4, /*dim=*/0)[0];
    ASSERT_EQ(slice_view.nbytes(), 128U);
    ASSERT_GE(slice_view.storage().nbytes(), 2048U);

    EncoderHostCache::WriteBackLimits tight_storage;
    tight_storage.d2h_queue_max_bytes = 512;
    EncoderHostCache storage_checked(base + "-storage-acct",
                                     "test-model",
                                     /*local_rank=*/0,
                                     /*local_world_size=*/1,
                                     /*bytes=*/256 * 1024,
                                     tight_storage);
    storage_checked.insert(key, MMType::IMAGE, slice_view);
    batch_embedding.zero_();
    storage_checked.flush();
    const auto saved = storage_checked.lookup(key, MMType::IMAGE);
    ASSERT_TRUE(saved.defined());
    EXPECT_TRUE(torch::equal(saved, torch::full_like(slice_view, 3.0f)));
    EXPECT_EQ(oversized->get_value(), initial_oversized);
    storage_checked.insert(key, MMType::IMAGE, batch_embedding);
    storage_checked.flush();
    EXPECT_EQ(oversized->get_value(), initial_oversized + 1);
  }

  // Burst async inserts and destroy immediately without flushing.
  {
    EncoderHostCache burst(base + "-shutdown",
                           "test-model",
                           /*local_rank=*/0,
                           /*local_world_size=*/1,
                           /*bytes=*/256 * 1024);
    for (int32_t i = 0; i < 16; ++i) {
      XXH3Key k{};
      k.data[0] = static_cast<uint8_t>(80 + i);
      burst.insert(k, MMType::IMAGE, embedding);
    }
  }
}

TEST(EncoderExecutorTest, SharesHostHitsButKeepsPerRequestDecisions) {
  EncoderHostCache host("encoder-duplicates:" + std::to_string(getpid()),
                        "test-model",
                        0,
                        1,
                        512 * 1024);
  EncoderExecutor executor(/*max_cache_bytes=*/0, /*single_rank=*/true);
  std::vector<MMData> requests;
  for (uint8_t key : {1, 1, 1, 2, 3}) {
    auto item = make_item(MMType::IMAGE, 0, torch::tensor({true}), key);
    item.mutable_state().trace = {.index = 0, .level = 3};
    const auto value = torch::full({1, 2}, static_cast<float>(key));
    item.add("pixel_values", -value);
    if (key != 1 || requests.empty()) {
      host.insert(item.state().schedule_data().key, MMType::IMAGE, value);
    }
    requests.emplace_back(MMType::IMAGE, MMItemVec{item});
  }
  host.flush();
  ModelInputParams params;
  params.multimodal.mm_data = MMBatchData(requests);
  params.multimodal.independent_encoder = true;
  params.multimodal.encoder_host_cache = &host;
  auto* physical = MULTI_COUNTER_encoder_cache_operations_total.get_stats(
      {"host_lookup", "hit"});
  auto* logical =
      MULTI_COUNTER_encoder_cache_items_total.get_stats({"host", "image"});
  const auto reads = physical->get_value();
  const auto hits = logical->get_value();
  executor.encode(params, [](const ModelInputParams& inputs) {
    EXPECT_FALSE(inputs.multimodal.mm_data.has("pixel_values"));
    return MMDict{};
  });
  EXPECT_EQ(physical->get_value() - reads, 3);
  EXPECT_EQ(logical->get_value() - hits, 5);
  ASSERT_EQ(params.multimodal.encoder_traces.size(), 5);
  for (const auto& bytes : params.multimodal.encoder_traces) {
    proto::EncoderWorkerTrace report;
    ASSERT_TRUE(report.ParseFromString(bytes));
    ASSERT_EQ(report.decisions_size(), 1);
    EXPECT_TRUE(encoder_trace_contract::valid_item(report.decisions(0)));
    EXPECT_EQ(report.decisions(0).source(), proto::EncoderItemTrace::HOST);
    EXPECT_EQ(report.decisions(0).action(), proto::EncoderItemTrace::REUSED);
  }
  const auto& batch = params.multimodal.mm_data.mm_data_vec();
  const auto value = [&](size_t index) {
    return batch[index]
        .items<MMItemVec>()
        .front()
        .get<torch::Tensor>("image|embedding")
        .value();
  };
  EXPECT_EQ(value(0).data_ptr(), value(1).data_ptr());
  EXPECT_EQ(value(0).data_ptr(), value(2).data_ptr());
  EXPECT_TRUE(torch::equal(value(3), torch::full({1, 2}, 2.0)));
  EXPECT_TRUE(torch::equal(value(4), torch::full({1, 2}, 3.0)));

  // The first position is incompatible. It must be recomputed without
  // losing the other two valid hits for the same key.
  auto longer = make_item(MMType::IMAGE, 0, torch::tensor({true, true}), 1);
  longer.add("pixel_values", torch::zeros({2, 2}));
  requests[0] = MMData(MMType::IMAGE, MMItemVec{longer});
  params.multimodal.mm_data = MMBatchData(requests);
  executor.encode(params, [](const ModelInputParams& inputs) {
    auto raw =
        inputs.multimodal.mm_data.get<torch::Tensor>("pixel_values").value();
    EXPECT_EQ(raw.size(0), 2);
    return MMDict{{"image|embedding", std::vector{raw}}};
  });
  const auto& mixed = params.multimodal.mm_data.mm_data_vec();
  EXPECT_EQ(mixed[0]
                .items<MMItemVec>()
                .front()
                .get<torch::Tensor>("image|embedding")
                ->size(0),
            2);
  EXPECT_EQ(mixed[1]
                .items<MMItemVec>()
                .front()
                .get<torch::Tensor>("image|embedding")
                ->size(0),
            1);
  EXPECT_EQ(physical->get_value() - reads, 6);
  EXPECT_EQ(logical->get_value() - hits, 9);
}

TEST(EncoderExecutorTest, VlmFollowerChecksSharedHitBeforeConsensus) {
  class Follower final : public ProcessGroup {
   public:
    Follower() : ProcessGroup(/*rank=*/1, /*world_size=*/2, torch::kCPU) {}

    void broadcast(torch::Tensor& hits, int32_t root_rank) override {
      EXPECT_EQ(root_rank, 0);
      on_broadcast();
      hits.fill_(1);
    }

    void allreduce(torch::Tensor& hits, c10d::ReduceOp op) override {
      EXPECT_EQ(op, c10d::ReduceOp::MIN);
      ASSERT_EQ(hits.numel(), 2);
      EXPECT_EQ(hits.sum().item<int32_t>(), 2);
      if (peer_missed) {
        hits.zero_();
      }
    }

    std::function<void()> on_broadcast;
    bool peer_missed = false;
  } group;

  const std::string name = "encoder-consensus-test:" + std::to_string(getpid());
  EncoderHostCache writer(name,
                          "test-model",
                          /*local_rank=*/0,
                          /*local_world_size=*/2,
                          /*bytes=*/256 * 1024);
  EncoderHostCache reader(name,
                          "test-model",
                          /*local_rank=*/1,
                          /*local_world_size=*/2,
                          /*bytes=*/0);
  EncoderExecutor executor(/*max_cache_bytes=*/0, /*single_rank=*/false);
  const auto pixels = torch::ones({1, 2});
  const auto embedding = -pixels;
  const double computed = COUNTER_VALUE(encoder_compute_items_total);
  auto* hits =
      MULTI_COUNTER_encoder_cache_items_total.get_stats({"host", "image"});
  const double before = hits->get_value();
  for (const bool peer_missed : {false, true}) {
    auto item = make_item(MMType::IMAGE,
                          /*offset=*/0,
                          torch::tensor({true}),
                          /*key=*/peer_missed ? 32 : 31);
    item.add("pixel_values", pixels);
    auto duplicate = item;
    duplicate.mutable_state().mutable_token_pos() = {1, 1};
    auto params = schedule(MMData(MMType::IMAGE, MMItemVec{item, duplicate}),
                           /*computed=*/0,
                           /*query_length=*/2);
    params.multimodal.encoder_host_cache = &reader;
    params.multimodal.encoder_group = &group;
    group.peer_missed = peer_missed;
    group.on_broadcast = [&] {
      writer.insert(item.state().schedule_data().key, MMType::IMAGE, embedding);
      writer.flush();
    };
    executor.prepare(params, [&](const ModelInputParams& inputs) -> MMDict {
      const auto raw =
          inputs.multimodal.mm_data.get<torch::Tensor>("pixel_values");
      EXPECT_EQ(raw.has_value(), peer_missed);
      if (raw) {
        EXPECT_EQ(raw->size(0), 1);
      }
      return raw ? MMDict{{"image|embedding", std::vector{*raw}}} : MMDict{};
    });
    EXPECT_TRUE(torch::equal(
        params.multimodal.mm_data.get<torch::Tensor>("image|embedding").value(),
        (peer_missed ? pixels : embedding).repeat({2, 1})));
    EXPECT_EQ(COUNTER_VALUE(encoder_compute_items_total), computed);
    EXPECT_EQ(hits->get_value(), before);
  }
}

TEST(EncoderExecutorTest, NonDriverEncoderUsesDriverHitMask) {
  class Follower final : public ProcessGroup {
   public:
    Follower() : ProcessGroup(/*rank=*/1, /*world_size=*/2, torch::kCPU) {}

    void broadcast(torch::Tensor& hits, int32_t root_rank) override {
      EXPECT_EQ(root_rank, 0);
      ASSERT_EQ(hits.numel(), 3);
      hits[0] = 1;
    }
  } group;

  auto hit =
      make_item(MMType::IMAGE, /*offset=*/0, torch::tensor({true}), /*key=*/31);
  // The driver's HBM hit removes the follower's original representative.
  // The other two items share its key but require twice as many tokens.
  auto miss = make_item(
      MMType::IMAGE, /*offset=*/1, torch::tensor({true, true}), /*key=*/31);
  hit.add("pixel_values", torch::zeros({1, 2}));
  const auto pixels = torch::ones({2, 2});
  miss.add("pixel_values", pixels);
  auto duplicate = miss;
  duplicate.mutable_state().mutable_token_pos() = {3, 2};
  auto params = schedule(MMData(MMType::IMAGE, MMItemVec{hit, miss, duplicate}),
                         /*computed=*/0,
                         /*query_length=*/5);
  params.multimodal.encoder_driver_only = true;
  params.multimodal.encoder_group = &group;

  EncoderExecutor executor(/*max_cache_bytes=*/0);
  executor.encode(params, [&](const ModelInputParams& inputs) -> MMDict {
    const auto cold =
        inputs.multimodal.mm_data.get<torch::Tensor>("pixel_values");
    EXPECT_TRUE(cold && torch::equal(*cold, pixels));
    return {{"image|embedding", cold.value().split(2)}};
  });
  const auto& items =
      params.multimodal.mm_data.mm_data_vec().front().items<MMItemVec>();
  const auto skipped = items[0].get<torch::Tensor>("image|embedding");
  EXPECT_TRUE(skipped && !skipped->defined());
  for (size_t i : {1, 2}) {
    EXPECT_TRUE(torch::equal(
        items[i].get<torch::Tensor>("image|embedding").value(), pixels));
  }
}

TEST(EncoderExecutorTest, CacheHitStillCallsEncode) {
  const auto pixels = torch::tensor({{1.0f, 2.0f}});
  auto supplied =
      make_item(MMType::IMAGE, /*offset=*/0, torch::tensor({true}), /*key=*/31);
  auto item = supplied;
  item.add("pixel_values", pixels);
  supplied.add("image|embedding", -pixels);
  EncoderExecutor executor(/*max_cache_bytes=*/1024);
  // A supplied embedding must leave the same key cold for the next request.
  const std::pair<const MMDataItem*, bool> requests[] = {
      {&supplied, false}, {&item, true}, {&item, false}};
  for (const auto& [input, needs_encode] : requests) {
    auto params = schedule(MMData(MMType::IMAGE, MMItemVec{*input}),
                           /*computed=*/0,
                           /*query_length=*/1);
    int32_t calls = 0;
    executor.prepare(params, [&](const ModelInputParams& inputs) -> MMDict {
      ++calls;
      const auto raw =
          inputs.multimodal.mm_data.get<torch::Tensor>("pixel_values");
      EXPECT_EQ(raw.has_value(), needs_encode);
      return raw ? MMDict{{"image|embedding", std::vector{*raw}}} : MMDict{};
    });
    EXPECT_EQ(calls, 1);
    EXPECT_TRUE(torch::equal(
        params.multimodal.mm_data.get<torch::Tensor>("image|embedding").value(),
        input == &supplied ? -pixels : pixels));
  }
}

TEST(EncoderExecutorTest, EncodesDuplicateColdItemsOnceAcrossModalities) {
  const std::pair<MMType, const char*> media[] = {
      {MMType::IMAGE, "pixel_values"},
      {MMType::VIDEO, "pixel_values_videos"},
      {MMType::AUDIO, "input_features"}};
  MMItemVec items;
  items.reserve(6);
  for (int32_t pos = 0; pos < 6; ++pos) {
    const auto& [type, raw_key] = media[pos % 3];
    // Same source hash across modalities must not alias different embeddings.
    auto item =
        make_item(type, /*offset=*/pos, torch::tensor({true}), /*key=*/1);
    item.add(raw_key, torch::full({1, 2}, pos % 3 + 1.0f));
    items.emplace_back(std::move(item));
  }
  const MMData request(MMType::IMAGE | MMType::VIDEO | MMType::AUDIO,
                       std::move(items));
  for (bool with_ctc : {false, true}) {
    const double computed = COUNTER_VALUE(encoder_compute_items_total);
    const double dedup = COUNTER_VALUE(encoder_batch_dedup_items_total);
    const double computed_tokens =
        COUNTER_VALUE(encoder_compute_mm_tokens_total);
    const double dedup_tokens =
        COUNTER_VALUE(encoder_batch_dedup_mm_tokens_total);
    auto* image_tokens =
        MULTI_COUNTER_encoder_cache_mm_tokens_total.get_stats({"hbm", "image"});
    const double initial_tokens = image_tokens->get_value();
    auto* hits =
        MULTI_COUNTER_encoder_cache_items_total.get_stats({"hbm", "image"});
    const double initial_hits = hits->get_value();
    SCOPED_TRACE(with_ctc);
    EncoderExecutor executor(/*max_cache_bytes=*/1024, /*single_rank=*/true);
    for (int32_t step = 0; step < 2; ++step) {
      SCOPED_TRACE(step);
      auto params = schedule(request, /*computed=*/0, /*query_length=*/6);
      executor.prepare(params, [&](const ModelInputParams& inputs) {
        MMDict results;
        for (const auto& [type, raw_key] : media) {
          const auto raw =
              inputs.multimodal.mm_data.get<torch::Tensor>(raw_key);
          EXPECT_EQ(raw.has_value(),
                    step == 0 || (with_ctc && type == MMType::AUDIO));
          if (!raw) {
            continue;
          }
          EXPECT_EQ(raw->size(0), 1);
          results.emplace(get_embedding_key(type),
                          raw->split(/*split_size=*/1, /*dim=*/0));
        }
        if (with_ctc && results.contains("audio|embedding")) {
          results["audio|ctc_ids"] = std::vector{torch::tensor({9})};
          results["audio|ctc_conf"] = std::vector{torch::tensor(0.75f)};
        }
        return results;
      });
      const double unique_cold = 3 + (step == 1 && with_ctc ? 1 : 0);
      EXPECT_EQ(COUNTER_VALUE(encoder_compute_items_total),
                computed + unique_cold);
      EXPECT_EQ(COUNTER_VALUE(encoder_batch_dedup_items_total),
                dedup + unique_cold);
      EXPECT_EQ(hits->get_value(), initial_hits + 2 * step);
      EXPECT_EQ(image_tokens->get_value(), initial_tokens + 2 * step);
      EXPECT_EQ(COUNTER_VALUE(encoder_compute_mm_tokens_total),
                computed_tokens + unique_cold);
      EXPECT_EQ(COUNTER_VALUE(encoder_batch_dedup_mm_tokens_total),
                dedup_tokens + unique_cold);
      EXPECT_EQ(bvar::Variable::describe_exposed(
                    "encoder_cache_token_hit_rate_window_valid"),
                "1");
      const auto& data = params.multimodal.mm_data;
      for (size_t i = 0; i < std::size(media); ++i) {
        EXPECT_TRUE(torch::equal(
            data.get<torch::Tensor>(get_embedding_key(media[i].first)).value(),
            torch::full({2, 2}, static_cast<float>(i) + 1.0f)));
      }
      if (!with_ctc) {
        continue;
      }
      const auto& encoded = data.mm_data_vec().front().items<MMItemVec>();
      ASSERT_EQ(encoded.size(), 6);
      for (size_t pos : {2u, 5u}) {
        const auto ids = encoded[pos].get<torch::Tensor>("audio|ctc_ids");
        const auto conf = encoded[pos].get<torch::Tensor>("audio|ctc_conf");
        EXPECT_EQ(ids.value().item<int32_t>(), 9);
        EXPECT_FLOAT_EQ(conf.value().item<float>(), 0.75f);
      }
    }
  }
}

TEST(EncoderExecutorTest, MissingMultimodalDataSkipsEncode) {
  EncoderExecutor executor(/*max_cache_bytes=*/0);
  int32_t calls = 0;
  executor.prepare(ModelInputParams{},
                   [&calls](const ModelInputParams& /*inputs*/) -> MMDict {
                     ++calls;
                     return {};
                   });
  EXPECT_EQ(calls, 0);
}

TEST(EncoderExecutorTest, UsesLogicalWindowsInsteadOfAttentionLayout) {
  MMDataItem first = make_item(MMType::IMAGE, 2, torch::tensor({true}), 11);
  MMDataItem second = make_item(MMType::IMAGE, 3, torch::tensor({true}), 12);
  first.add("pixel_values", torch::tensor({{1.0f, 2.0f}}));
  second.add("pixel_values", torch::tensor({{3.0f, 4.0f}}));
  auto params = schedule(MMData(MMType::IMAGE, MMItemVec{first, second}), 2, 2);
  // Attention rows can describe padding/expansion instead of logical requests.
  params.meta.num_sequences = 64;
  params.attention.host.kv_seq_lens = {0, 4};
  params.attention.host.q_seq_lens = {0, 4};
  EncoderExecutor executor(0);
  int32_t encoder_calls = 0;
  executor.prepare(
      params, [&encoder_calls](const ModelInputParams& inputs) -> MMDict {
        ++encoder_calls;
        EXPECT_EQ(inputs.execution_batch.num_reqs, 1);
        EXPECT_EQ(inputs.execution_batch.num_scheduled_tokens,
                  (std::vector<int32_t>{2}));
        EXPECT_EQ(inputs.execution_batch.num_computed_tokens,
                  (std::vector<int32_t>{2}));
        const torch::Tensor pixels =
            inputs.multimodal.mm_data.get<torch::Tensor>("pixel_values")
                .value();
        EXPECT_TRUE(
            torch::equal(pixels, torch::tensor({{1.0f, 2.0f}, {3.0f, 4.0f}})));
        return {{"image|embedding", pixels.mul(10).split(1)}};
      });
  EXPECT_EQ(encoder_calls, 1);
  EXPECT_TRUE(torch::equal(
      params.multimodal.mm_data.get<torch::Tensor>("image|embedding").value(),
      torch::tensor({{10.0f, 20.0f}, {30.0f, 40.0f}})));
  EXPECT_TRUE(torch::equal(
      params.multimodal.mm_data.get<torch::Tensor>("image|mask").value(),
      torch::tensor({true, true})));
}

class EncoderExecutorDeathTest : public ::testing::Test {
 protected:
  void SetUp() override { GTEST_FLAG_SET(death_test_style, "threadsafe"); }
};

TEST_F(EncoderExecutorDeathTest, RejectsMissingExecutionCounts) {
  MMDataItem item = make_item(MMType::IMAGE, 0, torch::tensor({true}), 18);
  auto params = schedule(MMData(MMType::IMAGE, MMItemVec{item}), 0, 1);
  EncoderExecutor executor(0);
  params.execution_batch = {};
  EXPECT_DEATH(
      executor.prepare(params,
                       [](const ModelInputParams&) -> MMDict { return {}; }),
      "multimodal encoder prepare requires execution_batch");

  params = schedule(MMData(MMType::IMAGE, MMItemVec{item}), 0, 1);
  params.execution_batch.num_computed_tokens.clear();
  EXPECT_DEATH(
      executor.prepare(params,
                       [](const ModelInputParams&) -> MMDict { return {}; }),
      "computed token counts do not match logical request count");
}

TEST_F(EncoderExecutorDeathTest, RejectsInvalidWindowCounts) {
  EXPECT_DEATH(EncoderEmbeddingGatherVisitor(/*num_computed_tokens=*/{-1},
                                             /*num_scheduled_tokens=*/{2}),
               "negative computed token count");
  EXPECT_DEATH(EncoderEmbeddingGatherVisitor(/*num_computed_tokens=*/{0},
                                             /*num_scheduled_tokens=*/{-1}),
               "negative scheduled token count");
  EXPECT_DEATH(EncoderEmbeddingGatherVisitor(/*num_computed_tokens=*/{0},
                                             /*num_scheduled_tokens=*/{}),
               "computed and scheduled token counts do not match");
  EXPECT_DEATH(
      EncoderEmbeddingGatherVisitor(
          /*num_computed_tokens=*/{0, 0},
          /*num_scheduled_tokens=*/{std::numeric_limits<int32_t>::max(), 1}),
      "scheduled token count exceeds multimodal mask capacity");
}

TEST_F(EncoderExecutorDeathTest, RejectsPrecomputedEmbeddingWithMissingRows) {
  MMDataItem item =
      make_item(MMType::IMAGE, 0, torch::tensor({true, true}), 13);
  item.add("image|embedding", torch::ones({1, 2}));
  auto params = schedule(MMData(MMType::IMAGE, MMItemVec{item}), 0, 2);
  EncoderExecutor executor(0);
  EXPECT_DEATH(
      executor.prepare(params,
                       [](const ModelInputParams& inputs) -> MMDict {
                         EXPECT_TRUE(inputs.multimodal.mm_data.data().empty());
                         return {};
                       }),
      "embedding rows do not match");
}

TEST_F(EncoderExecutorDeathTest, RejectsEncoderOutputWithMissingRows) {
  MMDataItem item =
      make_item(MMType::IMAGE, 0, torch::tensor({true, true}), 14);
  item.add("pixel_values", torch::ones({2, 2}));
  auto params = schedule(MMData(MMType::IMAGE, MMItemVec{item}), 0, 2);
  EncoderExecutor executor(0);
  EXPECT_DEATH(
      executor.prepare(
          params,
          [](const ModelInputParams& inputs) -> MMDict {
            const torch::Tensor pixels =
                inputs.multimodal.mm_data.get<torch::Tensor>("pixel_values")
                    .value();
            return {{"image|embedding",
                     std::vector<torch::Tensor>{pixels.narrow(0, 0, 1)}}};
          }),
      "embedding rows do not match");
}

TEST(EncoderExecutorTest, BoundsDetailsWithoutLosingRepeatedComputation) {
  proto::RequestObservationContext context;
  context.set_trace_level(3);
  EncoderTrace trace(context, 1, false);
  auto item = make_item(MMType::IMAGE, 0, torch::tensor({true}), 9);
  item.mutable_state().trace = {.index = 0, .level = 3};
  item.add("pixel_values", torch::ones({1, 2}));
  EncoderExecutor executor(0);
  for (int i = 0; i < 34; ++i) {
    auto params = schedule(MMData(MMType::IMAGE, MMItemVec{item}), 0, 1);
    params.meta.batch_id = i + 1;
    executor.prepare(params, [](const ModelInputParams& inputs) -> MMDict {
      return {{"image|embedding", std::vector{torch::ones({1, 2})}}};
    });
    ASSERT_EQ(params.multimodal.encoder_traces.size(), 1);
    proto::EncoderWorkerTrace report;
    ASSERT_TRUE(report.ParseFromString(params.multimodal.encoder_traces[0]));
    trace.local(report, 0);
  }
  proto::EngineTraceVisit visit;
  trace.snapshot(visit);
  const auto& cache = visit.encoder_cache();
  EXPECT_EQ(cache.coverage(), proto::EncoderCacheTrace::COMPLETE);
  EXPECT_EQ(cache.first().bypass().items(), 1);
  EXPECT_EQ(cache.events().computed().items(), 34);
  EXPECT_EQ(cache.net_reduction().mm_tokens(), -33);
  EXPECT_EQ(cache.items_size(), 32);
  EXPECT_EQ(cache.dropped_items(), 2);
  trace.missing();
  trace.snapshot(visit);
  EXPECT_EQ(cache.coverage(), proto::EncoderCacheTrace::PARTIAL);
  EXPECT_FALSE(cache.has_net_reduction());
  EXPECT_FALSE(cache.has_first());
}

TEST(EncoderExecutorTest, ReusesFullItemEncodingAcrossChunks) {
  MMDataItem item =
      make_item(MMType::IMAGE, 1, torch::ones({4}, torch::kBool), 1);
  item.mutable_state().trace = {.index = 0, .level = 3};
  item.add("pixel_values", torch::ones({4, 2}));
  const MMData request(MMType::IMAGE, MMItemVec{item});
  EncoderExecutor executor(1024);
  int32_t encoder_calls = 0;
  const torch::Tensor full = torch::tensor(
      {{10.0f, 11.0f}, {20.0f, 21.0f}, {30.0f, 31.0f}, {40.0f, 41.0f}});
  const auto encode = [&encoder_calls,
                       &full](const ModelInputParams& params) -> MMDict {
    const auto& inputs = params.multimodal.mm_data;
    if (!inputs.has("pixel_values")) {
      return {};
    }
    ++encoder_calls;
    return {{"image|embedding", std::vector<torch::Tensor>{full}}};
  };
  auto first = schedule(request, 0, 3);
  executor.prepare(first, encode);
  EXPECT_EQ(encoder_calls, 1);
  EXPECT_TRUE(torch::equal(
      first.multimodal.mm_data.get<torch::Tensor>("image|embedding").value(),
      full.slice(0, 0, 2)));
  EXPECT_TRUE(torch::equal(
      first.multimodal.mm_data.get<torch::Tensor>("image|mask").value(),
      torch::tensor({false, true, true})));

  auto second = schedule(request, 3, 3);
  executor.prepare(second, encode);
  proto::RequestObservationContext context;
  context.set_trace_level(3);
  EncoderTrace trace(context, 1, false);
  proto::EncoderWorkerTrace report;
  for (const auto* chunk : {&first, &second}) {
    ASSERT_EQ(chunk->multimodal.encoder_traces.size(), 1);
    ASSERT_TRUE(report.ParseFromString(chunk->multimodal.encoder_traces[0]));
    ASSERT_EQ(report.decisions_size(), 1);
    EXPECT_EQ(report.decisions(0).embedding_bytes(), full.nbytes());
    trace.local(report, 0);
  }
  proto::EngineTraceVisit visit;
  trace.snapshot(visit);
  const auto& cache = visit.encoder_cache();
  EXPECT_EQ(cache.first().cold().mm_tokens(), 4);
  EXPECT_EQ(cache.first().hbm().items(), 0);
  EXPECT_EQ(cache.events().hbm().mm_tokens(), 4);
  EXPECT_EQ(cache.events().computed().items(), 1);
  EXPECT_EQ(cache.avoided().items(), 0);
  EXPECT_EQ(cache.items_size(), 2);
  EXPECT_TRUE(visit.timing().encoder().has_executor_max_ms());
  EXPECT_EQ(encoder_calls, 1);
  EXPECT_TRUE(torch::equal(
      second.multimodal.mm_data.get<torch::Tensor>("image|embedding").value(),
      full.slice(0, 2, 4)));
  EXPECT_TRUE(torch::equal(
      second.multimodal.mm_data.get<torch::Tensor>("image|mask").value(),
      torch::tensor({true, true, false})));
}

TEST(EncoderExecutorTest, EncodesOnlyCacheMissesInMixedModalityBatch) {
  MMDataItem image = make_item(MMType::IMAGE, 0, torch::tensor({true}), 7);
  image.add("pixel_values", torch::tensor({{1.0f, 2.0f}}));
  MMDataItem video =
      make_item(MMType::VIDEO, 1, torch::tensor({true, false, true}), 8);
  video.add("pixel_values_videos", torch::tensor({{3.0f, 4.0f}, {5.0f, 6.0f}}));
  EncoderExecutor executor(/*max_cache_bytes=*/1024, /*single_rank=*/true);
  int32_t image_encodes = 0;
  int32_t video_encodes = 0;
  const auto encode = [&image_encodes, &video_encodes](
                          const ModelInputParams& params) -> MMDict {
    const auto& inputs = params.multimodal.mm_data;
    MMDict outputs;
    if (inputs.has("pixel_values")) {
      ++image_encodes;
      outputs["image|embedding"] = std::vector<torch::Tensor>{
          inputs.get<torch::Tensor>("pixel_values").value() * 10};
    }
    if (inputs.has("pixel_values_videos")) {
      EXPECT_EQ(inputs.mm_data_vec().front().size(), 2);
      ++video_encodes;
      outputs["video|embedding"] = std::vector<torch::Tensor>{
          inputs.get<torch::Tensor>("pixel_values_videos").value() * 10};
    }
    return outputs;
  };
  auto warmup = schedule(MMData(MMType::IMAGE, MMItemVec{image}), 0, 1);
  executor.prepare(warmup, encode);
  EXPECT_EQ(image_encodes, 1);
  EXPECT_EQ(video_encodes, 0);

  const MMData request(MMType::IMAGE | MMType::VIDEO, MMItemVec{image, video});
  auto mixed = schedule(request, 0, 4);
  executor.prepare(mixed, encode);
  EXPECT_EQ(image_encodes, 1);
  EXPECT_EQ(video_encodes, 1);
  EXPECT_TRUE(torch::equal(
      mixed.multimodal.mm_data.get<torch::Tensor>("image|embedding").value(),
      torch::tensor({{10.0f, 20.0f}})));
  EXPECT_TRUE(torch::equal(
      mixed.multimodal.mm_data.get<torch::Tensor>("video|embedding").value(),
      torch::tensor({{30.0f, 40.0f}, {50.0f, 60.0f}})));
  EXPECT_TRUE(torch::equal(
      mixed.multimodal.mm_data.get<torch::Tensor>("image|mask").value(),
      torch::tensor({true, false, false, false})));
  EXPECT_TRUE(torch::equal(
      mixed.multimodal.mm_data.get<torch::Tensor>("video|mask").value(),
      torch::tensor({false, true, false, true})));

  auto cached = schedule(request, 0, 4);
  executor.prepare(cached, encode);
  EXPECT_EQ(image_encodes, 1);
  EXPECT_EQ(video_encodes, 1);
  EXPECT_TRUE(torch::equal(
      cached.multimodal.mm_data.get<torch::Tensor>("video|embedding").value(),
      mixed.multimodal.mm_data.get<torch::Tensor>("video|embedding").value()));
}

TEST(EncoderExecutorTest, ReencodesEvictedItem) {
  const torch::Tensor first_features = torch::tensor({{1.0f, 2.0f}});
  const torch::Tensor second_features = torch::tensor({{3.0f, 4.0f}});
  MMDataItem first = make_item(MMType::IMAGE, 0, torch::tensor({true}), 9);
  first.add("pixel_values", first_features);
  MMDataItem second = make_item(MMType::IMAGE, 0, torch::tensor({true}), 10);
  second.add("pixel_values", second_features);
  EncoderExecutor executor(static_cast<int64_t>(first_features.nbytes()));
  int32_t encoder_calls = 0;
  const auto encode =
      [&encoder_calls](const ModelInputParams& params) -> MMDict {
    const auto& inputs = params.multimodal.mm_data;
    if (!inputs.has("pixel_values")) {
      return {};
    }
    ++encoder_calls;
    return {{"image|embedding",
             std::vector<torch::Tensor>{
                 inputs.get<torch::Tensor>("pixel_values").value() * 10}}};
  };
  const auto prepare = [&executor, &encode](const MMDataItem& item) {
    auto batch = schedule(MMData(MMType::IMAGE, MMItemVec{item}), 0, 1);
    executor.prepare(batch, encode);
    return batch.multimodal.mm_data.get<torch::Tensor>("image|embedding")
        .value();
  };
  EXPECT_TRUE(torch::equal(prepare(first), first_features * 10));
  EXPECT_EQ(encoder_calls, 1);
  EXPECT_TRUE(torch::equal(prepare(first), first_features * 10));
  EXPECT_EQ(encoder_calls, 1);
  EXPECT_TRUE(torch::equal(prepare(second), second_features * 10));
  EXPECT_EQ(encoder_calls, 2);
  EXPECT_TRUE(torch::equal(prepare(first), first_features * 10));
  EXPECT_EQ(encoder_calls, 3);
}

TEST(EncoderExecutorTest, CombinesPrecomputedAndEncodedItemsInPromptOrder) {
  MMDataItem video =
      make_item(MMType::VIDEO, 0, torch::tensor({true, false, true}), 2);
  video.add("video|embedding", torch::tensor({{21.0f, 22.0f}, {23.0f, 24.0f}}));
  MMDataItem image = make_item(MMType::IMAGE, 3, torch::tensor({true}), 3);
  image.add("pixel_values", torch::ones({1, 2}));
  auto batch = schedule(
      MMData(MMType::IMAGE | MMType::VIDEO, MMItemVec{video, image}), 0, 4);
  EncoderExecutor executor(0);
  executor.prepare(batch, [](const ModelInputParams& params) -> MMDict {
    const auto& inputs = params.multimodal.mm_data;
    EXPECT_FALSE(inputs.has("video|embedding"));
    EXPECT_TRUE(inputs.has("pixel_values"));
    return {{"image|embedding",
             std::vector<torch::Tensor>{torch::tensor({{11.0f, 12.0f}})}}};
  });
  EXPECT_TRUE(torch::equal(
      batch.multimodal.mm_data.get<torch::Tensor>("video|mask").value(),
      torch::tensor({true, false, true, false})));
  EXPECT_TRUE(torch::equal(
      batch.multimodal.mm_data.get<torch::Tensor>("image|mask").value(),
      torch::tensor({false, false, false, true})));
  EXPECT_TRUE(torch::equal(
      batch.multimodal.mm_data.get<torch::Tensor>("video|embedding").value(),
      torch::tensor({{21.0f, 22.0f}, {23.0f, 24.0f}})));
}

TEST(EncoderExecutorTest, AudioGapChunkHasNoReplacementRows) {
  MMDataItem audio =
      make_item(MMType::AUDIO, 0, torch::tensor({true, false, false, true}), 4);
  audio.add("audio|embedding", torch::tensor({{10.0f, 11.0f}, {20.0f, 21.0f}}));
  auto batch = schedule(MMData(MMType::AUDIO, MMItemVec{audio}), 1, 2);
  EncoderExecutor executor(0);
  executor.prepare(batch, [](const ModelInputParams& params) -> MMDict {
    const auto& inputs = params.multimodal.mm_data;
    EXPECT_TRUE(inputs.data().empty());
    return {};
  });
  EXPECT_EQ(batch.multimodal.mm_data.get<torch::Tensor>("audio|embedding")
                .value()
                .size(0),
            0);
  EXPECT_TRUE(torch::equal(
      batch.multimodal.mm_data.get<torch::Tensor>("audio|mask").value(),
      torch::tensor({false, false})));
}

TEST(EncoderExecutorTest, PreservesMaskRowsAcrossItemsOfTheSameModality) {
  MMDataItem first =
      make_item(MMType::IMAGE, 0, torch::tensor({true, false}), 5);
  MMDataItem second = make_item(MMType::IMAGE, 2, torch::tensor({true}), 6);
  first.add("image|embedding", torch::tensor({{1.0f, 2.0f}}));
  second.add("image|embedding", torch::tensor({{3.0f, 4.0f}}));
  auto batch = schedule(MMData(MMType::IMAGE, MMItemVec{first, second}), 0, 3);
  EncoderExecutor executor(0);
  executor.prepare(batch, [](const ModelInputParams& params) -> MMDict {
    const auto& inputs = params.multimodal.mm_data;
    EXPECT_TRUE(inputs.data().empty());
    return {};
  });
  const auto mask =
      batch.multimodal.mm_data.get<torch::Tensor>("image|mask").value();
  const auto embeddings =
      batch.multimodal.mm_data.get<torch::Tensor>("image|embedding").value();
  EXPECT_EQ(mask.device(), embeddings.device());
  EXPECT_EQ(mask.scalar_type(), torch::kBool);
  EXPECT_TRUE(torch::equal(mask, torch::tensor({true, false, true})));
  EXPECT_TRUE(
      torch::equal(embeddings, torch::tensor({{1.0f, 2.0f}, {3.0f, 4.0f}})));
}

TEST(EncoderExecutorTest, ForwardsNoConcatKeysToGatherVisitor) {
  MMDataItem first = make_item(MMType::IMAGE, 0, torch::tensor({true}), 7);
  first.add("pixel_values", torch::ones({1, 3, 2, 2}, torch::kBFloat16));
  first.add("image_grid_thw", torch::tensor({{1, 2, 2}}, torch::kInt64));
  MMDataItem second = make_item(MMType::IMAGE, 1, torch::tensor({true}), 8);
  second.add("pixel_values", torch::full({2, 3, 2, 2}, 2.0, torch::kBFloat16));
  second.add("image_grid_thw", torch::tensor({{1, 2, 4}}, torch::kInt64));
  auto batch = schedule(MMData(MMType::IMAGE, MMItemVec{first, second}), 0, 2);
  EncoderExecutor executor(/*max_cache_bytes=*/0,
                           /*single_rank=*/false,
                           /*no_concat_keys=*/{"pixel_values"});
  bool callback_invoked = false;
  executor.prepare(batch, [&](const ModelInputParams& params) -> MMDict {
    callback_invoked = true;
    const auto& inputs = params.multimodal.mm_data;
    const auto pixels = inputs.get<std::vector<torch::Tensor>>("pixel_values");
    EXPECT_TRUE(pixels.has_value());
    if (pixels.has_value()) {
      EXPECT_EQ(pixels->size(), 2u);
    }
    const auto grids = inputs.get<torch::Tensor>("image_grid_thw");
    EXPECT_TRUE(grids.has_value());
    if (grids.has_value()) {
      EXPECT_EQ(grids->size(0), 2);
    }
    return {{"image|embedding",
             std::vector<torch::Tensor>{torch::tensor({{1.0f, 2.0f}}),
                                        torch::tensor({{3.0f, 4.0f}})}}};
  });
  EXPECT_TRUE(callback_invoked);
}

}  // namespace
}  // namespace xllm
