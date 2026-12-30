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

#include <gtest/gtest.h>

#include <future>
#include <torch/csrc/distributed/c10d/HashStore.hpp>

#include "core/framework/parallel_state/collective_communicator.h"
#include "core/framework/parallel_state/dit_collective_communicator.h"
#include "core/framework/parallel_state/parallel_state.h"
#if defined(USE_MUSA)
#include "core/framework/parallel_state/musa_process_group.h"
#endif

namespace xllm {
namespace {

#if defined(USE_MUSA)
TEST(CollectiveCommunicatorPolicyTest, MusaHostCollectivesReuseSharedSlots) {
  auto store = c10::make_intrusive<c10d::HashStore>();
  // Leave an incomplete generation behind before the first full rendezvous.
  store->setTimeout(std::chrono::milliseconds(30));
  EXPECT_THROW(make_musa_group_store(store, "host_test", 0, 2), c10::Error);
  // With rank 2 missing, neither participant can enter the next phase.
  auto first_peer = std::async(std::launch::async, [&] {
    return make_musa_group_store(store, "host_test", 1, 3);
  });
  EXPECT_THROW(make_musa_group_store(store, "host_test", 0, 3), c10::Error);
  EXPECT_THROW(first_peer.get(), c10::Error);

  store->setTimeout(std::chrono::seconds(10));
  auto retry = [&](int32_t rank) {
    auto group = make_musa_group_store(store, "host_test", rank, 3);
    group->set("member" + std::to_string(rank), "ready");
    group->wait({"member0", "member1", "member2"});
  };
  auto retry_peer = std::async(std::launch::async, retry, 1);
  auto late_peer = std::async(std::launch::async, retry, 2);
  retry(0);
  retry_peer.get();
  late_peer.get();

  auto run = [&](int32_t rank) {
    auto create_group = [&] {
      auto instance = make_musa_group_store(store, "host_test", rank, 2);
      return MusaShmCollective::create(rank, 2, 0, "host_test", *instance);
    };
    auto group = create_group();
    ASSERT_NE(group, nullptr);
    // A short final chunk reuses the start of the same 4 MiB staging slot.
    auto input = torch::full({1024 * 1024 + 3}, rank + 1, torch::kInt32);
    std::vector<torch::Tensor> peers = {torch::empty_like(input),
                                        torch::empty_like(input)};
    group->allgather(input, peers);
    EXPECT_TRUE(peers[0].eq(1).all().item<bool>());
    EXPECT_TRUE(peers[1].eq(2).all().item<bool>());
    group->allreduce(input, c10d::ReduceOp::SUM);
    EXPECT_TRUE(input.eq(3).all().item<bool>());
    input.fill_(rank + 1);
    group->broadcast(input, 1);
    EXPECT_TRUE(input.eq(2).all().item<bool>());
    auto rows = torch::arange(4, torch::kBFloat16) + rank;
    auto local = torch::empty({2}, rows.options());
    group->reduce_scatter(rows, local);
    EXPECT_TRUE(torch::equal(local, torch::tensor({1, 3}) + rank * 4));

    // Reopen the same group on the same store while old keys are still live.
    group.reset();
    group = create_group();
    ASSERT_NE(group, nullptr);
    auto mismatch = torch::zeros({rank + 1}, torch::kInt32);
    EXPECT_THROW(group->broadcast(mismatch, 0), c10::Error);
    auto empty = torch::empty({0}, torch::kInt32);
    EXPECT_THROW(group->broadcast(rank == 0 ? empty : mismatch, 0), c10::Error);
    auto scalar = torch::full({1}, rank + 1, torch::kInt32);
    group->allreduce(scalar, c10d::ReduceOp::SUM);
    EXPECT_EQ(scalar.item<int32_t>(), 3);
    EXPECT_THROW(group->allreduce(empty, c10d::ReduceOp::AVG), c10::Error);
    group = create_group();
    ASSERT_NE(group, nullptr);
    // One invalid reduction must also release the peer waiting for its input.
    EXPECT_THROW(
        group->allreduce(empty,
                         rank == 0 ? c10d::ReduceOp::AVG : c10d::ReduceOp::SUM),
        c10::Error);
  };
  auto peer = std::async(std::launch::async, run, 1);
  run(0);
  peer.get();
}
#endif

#if defined(USE_NPU)
TEST(CollectiveCommunicatorPolicyTest, DiTSubgroupsHaveIndependentStoreKeys) {
  c10::intrusive_ptr<c10d::Store> world =
      c10::make_intrusive<c10d::HashStore>();
  world->set("key", "world");
  dit_subgroup_store(world, "sp", 0)->set("key", "sp0");
  dit_subgroup_store(world, "sp", 1)->set("key", "sp1");
  dit_subgroup_store(world, "ep", 0)->set("key", "ep0");
  EXPECT_EQ(world->get_to_str("key"), "world");
  EXPECT_EQ(dit_subgroup_store(world, "sp", 0)->get_to_str("key"), "sp0");
  EXPECT_EQ(dit_subgroup_store(world, "sp", 1)->get_to_str("key"), "sp1");
  EXPECT_EQ(dit_subgroup_store(world, "ep", 0)->get_to_str("key"), "ep0");
}
#endif

TEST(CollectiveCommunicatorPolicyTest, DiTOmittedCfgSizeIsOneForParallelArgs) {
  // An omitted --cfg_size arrives as -1. The communicator resolves it to 1
  // before ParallelArgs and DiTMapping are built, so both describe the same
  // cfg groups.
  DiTCollectiveCommunicator communicator(/*global_rank=*/0,
                                         /*world_size=*/8,
                                         /*dit_dp_size=*/1,
                                         /*dit_tp_size=*/1,
                                         /*dit_sp_size=*/8,
                                         /*dit_cfg_size=*/-1,
                                         /*dit_vae_size=*/1,
                                         /*dit_text_encoder_tp_size=*/1,
                                         /*ep_size=*/1);

  EXPECT_EQ(communicator.parallel_args()->cfg_size(), 1);
  EXPECT_EQ(communicator.parallel_args()->get_group_size_by_type("cfg"), 1);
}

TEST(CollectiveCommunicatorPolicyTest,
     DiscoversRemoteSubgroupRootWithoutRankTable) {
  c10d::HashStore store;
  auto remote = std::async(std::launch::async, [&store] {
    return exchange_process_group_hosts(
        store, /*global_rank=*/1, /*world_size=*/2, "192.0.2.2");
  });
  const std::vector<std::string> hosts = exchange_process_group_hosts(
      store, /*global_rank=*/0, /*world_size=*/2, "192.0.2.1");
  EXPECT_EQ(hosts, remote.get());
  EXPECT_EQ(hosts.at(0), "192.0.2.1");
  EXPECT_EQ(hosts.at(1), "192.0.2.2");
}

TEST(CollectiveCommunicatorPolicyTest,
     CpIndependentTpPreservesDpAndClearsContextSharding) {
  const torch::Device device(torch::kCPU);
  // Two independent DP batches, each with four CP ranks and two TP ranks.
  for (int32_t rank = 0; rank < 16; ++rank) {
    ProcessGroup target_tp(rank % 2, /*world_size=*/2, device);
    ProcessGroup tp_cp(rank % 8, /*world_size=*/8, device);
    ProcessGroup cp((rank % 8) / 2, /*world_size=*/4, device);
    ParallelArgs target(rank, /*world_size=*/16, /*process_group=*/nullptr);
    target.dp_size(2).cp_size(4).tp_size(2).kv_split_size(4);
    target.tp_group_ = &target_tp;
    target.tp_cp_group_ = &tp_cp;
    target.cp_group_ = &cp;
    target.dcp_group_ = &cp;
    target.dcp_topology_ = parallel_state::build_contiguous_dcp_topology(
        rank, /*world_size=*/16, /*dp_size=*/2, /*dcp_size=*/4);

    const ParallelArgs draft =
        parallel_state::get_cp_independent_tp_parallel_args(target);
    EXPECT_EQ(draft.rank(), rank);
    EXPECT_EQ(draft.world_size(), 16);
    EXPECT_EQ(draft.dp_size(), 2);
    EXPECT_EQ(draft.tp_size(), 8);
    EXPECT_EQ(draft.tp_group_, &tp_cp);
    EXPECT_EQ(draft.lm_head_group_, nullptr);
    EXPECT_EQ(draft.cp_size(), 1);
    EXPECT_EQ(draft.kv_split_size_effective(), 1);
    EXPECT_EQ(draft.cp_group_, nullptr);
    EXPECT_EQ(draft.dcp_group_, nullptr);
    EXPECT_FALSE(draft.dcp_topology_.has_value());
    EXPECT_EQ(target.cp_size(), 4);
    EXPECT_EQ(target.tp_group_, &target_tp);
    EXPECT_TRUE(target.dcp_topology_.has_value());
  }
}

TEST(CollectiveCommunicatorPolicyTest,
     MapsPipelineAndKvSplitRanksWithinReplicas) {
  for (int32_t global_rank = 0; global_rank < 8; ++global_rank) {
    ParallelArgs args(global_rank, /*world_size=*/8, /*process_group=*/nullptr);
    args.kv_split_size(2);
    EXPECT_FALSE(args.dcp_topology_.has_value());
    EXPECT_EQ(args.kv_split_rank(), global_rank / 4);
    args.dp_size(2).kv_split_size(1).pp_size(2);
    EXPECT_EQ(args.attention_tp_size(), 2);
    EXPECT_EQ(args.pp_rank(), (global_rank % 4) / 2);
  }
  ParallelArgs args(0, 8, nullptr);
  args.pp_size(2).cp_size(2);
  EXPECT_DEATH_IF_SUPPORTED(static_cast<void>(args.attention_tp_size()),
                            "cp_size=1");
  args.cp_size(1).kv_split_size(2);
  EXPECT_DEATH_IF_SUPPORTED(static_cast<void>(args.attention_tp_size()),
                            "kv_split_size=1");
  args.kv_split_size(1).pp_size(3);
  EXPECT_DEATH_IF_SUPPORTED(static_cast<void>(args.attention_tp_size()),
                            "Pipeline stages");
  args.pp_size(0);
  EXPECT_DEATH_IF_SUPPORTED(static_cast<void>(args.attention_tp_size()),
                            "pp_size");
}

TEST(CollectiveCommunicatorPolicyTest,
     PreservesNativeDcpGroupRankWithoutTopology) {
  ProcessGroup dcp_group(
      /*rank=*/1, /*world_size=*/2, torch::Device(torch::kCPU));
  ParallelArgs args(/*rank=*/1, /*world_size=*/8, /*process_group=*/nullptr);
  args.kv_split_size(2);
  args.dcp_group_ = &dcp_group;
  EXPECT_FALSE(args.dcp_topology_.has_value());
  EXPECT_EQ(args.kv_split_rank(), 1);
}

TEST(CollectiveCommunicatorPolicyTest, MoETpGroupIdentityFollowsReusePolicy) {
  // Bare ProcessGroup instances carry no backend communicator: construction
  // and destruction are safe while the pg_ backend handle stays null.
  ProcessGroup tp_group(
      /*rank=*/0, /*world_size=*/4, torch::Device(torch::kCPU));
  ProcessGroup world_group(
      /*rank=*/0, /*world_size=*/4, torch::Device(torch::kCPU));
  ASSERT_NE(&tp_group, &world_group);

  // DP1/EP1 with an equivalent TP rank set: dense and MoE collectives share
  // the very same TP communicator object.
  EXPECT_EQ(select_moe_tp_group(&tp_group,
                                &world_group,
                                /*dp_size=*/1,
                                /*tp_size=*/4,
                                /*moe_tp_size=*/4),
            &tp_group);

  // DP>1 or a non-equivalent MoE TP size keeps the world process group.
  EXPECT_EQ(select_moe_tp_group(&tp_group,
                                &world_group,
                                /*dp_size=*/2,
                                /*tp_size=*/2,
                                /*moe_tp_size=*/4),
            &world_group);
  EXPECT_EQ(select_moe_tp_group(&tp_group,
                                &world_group,
                                /*dp_size=*/1,
                                /*tp_size=*/2,
                                /*moe_tp_size=*/4),
            &world_group);
  // dp_size > 1 with moe_tp_size == tp_size is the width
  // resolve_moe_tp_size() returns for an opted-in caller whatever dp_size says,
  // so it is what a wrongly-set `moe_tp_scoped_to_cp_cohort` flag would produce
  // here. The selection must still refuse the cohort's TP communicator: the
  // caller-side dp_size == 1 gate (worker_server.cpp) keeps the published flag
  // and the chosen group consistent, and this pins the half that makes a wrong
  // flag harmless instead of world-mixing.
  EXPECT_EQ(select_moe_tp_group(&tp_group,
                                &world_group,
                                /*dp_size=*/2,
                                /*tp_size=*/4,
                                /*moe_tp_size=*/4),
            &world_group);
}

}  // namespace
}  // namespace xllm
