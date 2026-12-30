include(cc_test)

add_subdirectory(profile)

# Probe ownership and release proofs can be checked without device startup.
cc_test(
  NAME
    pd_cleanup_test
  CPU_ONLY
  SRCS
    pd_cleanup_test.cpp
  DEPS
    proto::xllm_proto
    GTest::gtest_main
)

# Exercise response-pool ordering without the scheduler's global device setup.
cc_test(
  NAME
    request_phase_output_test
  CPU_ONLY
  GROUPED
  SRCS
    request_phase_output_test.cpp
    ${PROJECT_SOURCE_DIR}/xllm/core/scheduler/async_response_processor.cpp
  DEPS
    :batch
    :config
    :request
    :util
    GTest::gtest_main
)
target_link_libraries(request_phase_output_test PUBLIC
    Python::Python
    $<$<BOOL:${USE_NPU}>:ascendcl>
    $<$<BOOL:${USE_NPU}>:hccl>
    $<$<BOOL:${USE_NPU}>:c_sec>
    $<$<BOOL:${USE_NPU}>:nnopbase>)
# Batch pulls runtime's params_utils, which needs request's DiT input sources.
# Rescan these archives by path without merging their transitive target cycles.
target_link_libraries(request_phase_output_test PRIVATE
  "$<LINK_GROUP:RESCAN,$<TARGET_FILE:runtime>,$<TARGET_FILE:batch>,$<TARGET_FILE:request>>")

# BatchFactory fixes dp_size on first use, and AsyncDp memory-metric checks
# assume a clean counter baseline; keep DP=2 cases isolated and shard
# the ~345 remaining DP=1 cases across 4 grouped processes.
cc_test(
  NAME
    scheduler_test
  GROUPED
  SHARDS 4
  ISOLATE_CASES
    ReservationTest.DecodeLedgerObservesHandoffAndCancellation
    ContinuousSchedulerRerankTest.KeepsEachQwen3GroupOnOneDataParallelRank
    ContinuousSchedulerTest.AsyncDpReusesFastGroupAndDefersCancellation
    ContinuousSchedulerTest.AsyncDpRankFailureFailsGroupAndOtherRankContinues
    ContinuousSchedulerTest.AsyncDpPlacesFullPromptInGroupWithEnoughBudget
    ContinuousSchedulerTest.AsyncDpRetiredRankFailsOverBudgetHeadRequest
    ContinuousSchedulerTest.AsyncDpFailsStaticOverBudgetHeadWithInflightGroups
    ContinuousSchedulerTest.FullBatchChunkLeavesRoomForPeerDpRank
    ContinuousSchedulerTest.AsyncDpFairTokenBudgetCapsIdleGroupOnBusyRound
    ContinuousSchedulerTest.AsyncDpResamplesMemoryMetricsAtIdleHarvest
    ContinuousSchedulerTest.AsyncDpRecordsStepObservations
  SRCS
    disagg_pd_scheduler_test.cpp
    continuous_scheduler_test.cpp
    scheduler_policy_test.cpp
  DEPS
    :config
    :embedding_receive_state
    :scheduler
    :xllm_server
    :block
    GTest::gtest_main
    $<$<BOOL:${USE_NPU}>:nnopbase>
)
cc_test(
  NAME
    linear_prefix_admission_policy_test
  GROUPED
  CPU_ONLY
  SRCS
    linear_prefix_admission_policy_test.cpp
  DEPS
    :config
    :embedding_receive_state
    :scheduler
    :xllm_server
    :block
    GTest::gtest_main
    $<$<BOOL:${USE_NPU}>:nnopbase>
)
# Reservation tests use CPU fake engines and loopback RPCs. The dedicated
# target avoids scheduler_test's unconditional NPU environment. BatchFactory
# fixes its DP size on first use, so the new DP=2 scheduling case must also
# run separately from older reservation tests that prepare DP=1 Prefill.
cc_test(
  NAME disagg_pd_scheduler_cpu_test
  CPU_ONLY
  GTEST_SUITE ReservationTest
  ARGS --gtest_filter=ReservationTest.*-ReservationTest.DecodeLedgerObservesHandoffAndCancellation
  TIMEOUT 120
  SRCS disagg_pd_scheduler_test.cpp
  DEPS :config :embedding_receive_state :scheduler :xllm_server :block
       GTest::gtest_main $<$<BOOL:${USE_NPU}>:nnopbase>
)

# Preserve the same assertions and binary while giving this case its own
# process-global BatchFactory. The grouped entry above retains all other cases.
add_test(NAME DecodeLoadObservationCPU
  COMMAND $<TARGET_FILE:disagg_pd_scheduler_cpu_test>
    --gtest_filter=ReservationTest.DecodeLedgerObservesHandoffAndCancellation)
set_tests_properties(DecodeLoadObservationCPU PROPERTIES
  TIMEOUT 120 LABELS "cpu;target:disagg_pd_scheduler_cpu_test")


cc_test(
  NAME
    pd_decode_restore_test
  CPU_ONLY
  SRCS
    pd_decode_restore_test.cpp
  DEPS
    :config
    :scheduler
    :xllm_server
    :block
    GTest::gtest_main
    $<$<BOOL:${USE_NPU}>:nnopbase>
)
cc_test(
  NAME
    pd_inflight_lifetime_test
  CPU_ONLY
  SRCS
    pd_inflight_lifetime_test.cpp
  DEPS
    :config
    :scheduler
    :xllm_server
    :block
    GTest::gtest_main
    $<$<BOOL:${USE_NPU}>:nnopbase>
)
# Isolate process-global response metrics without starting model workers.
cc_test(
  NAME
    dit_scheduler_test
  CPU_ONLY
  SRCS
    dit_scheduler_test.cpp
  DEPS
    :config
    :scheduler
    :xllm_server
    :block
    GTest::gtest_main
    $<$<BOOL:${USE_NPU}>:torch_npu>
    $<$<BOOL:${USE_NPU}>:torch_python>
    $<$<BOOL:${USE_NPU}>:nnopbase>
)
set_tests_properties(
  DiTResponseMetricsTest.OutputBuildEndsBeforeCallback
  PROPERTIES TIMEOUT 60)

foreach(test_target scheduler_test linear_prefix_admission_policy_test disagg_pd_scheduler_cpu_test pd_decode_restore_test pd_inflight_lifetime_test dit_scheduler_test)
  target_link_libraries(${test_target}
                        PUBLIC
                        Python::Python
                        $<$<BOOL:${USE_NPU}>:ascendcl>
                        $<$<BOOL:${USE_NPU}>:hccl>
                        $<$<BOOL:${USE_NPU}>:c_sec>)
  if(USE_NPU)
    # Keep target dependencies so CMake repeats the complete static-library SCC.
    # A partial RESCAN group can introduce API/runtime references too late.
    target_link_libraries(${test_target} PRIVATE :xllm_server)
  elseif(test_target STREQUAL "dit_scheduler_test")
    # Rescan execution/request archives without merging shared target cycles.
    # batch.cpp consumes request_timing, so that archive belongs in the rescan
    # group too; otherwise libbatch.a's later repetition reintroduces its
    # symbols after the last request_timing scan.
    # Runtime and block objects also consume provider and prefix-cache symbols.
    target_link_libraries(${test_target} PRIVATE
      "$<LINK_GROUP:RESCAN,xllm_server,xgrammar_constraint,$<TARGET_FILE:runtime>,$<TARGET_FILE:batch>,$<TARGET_FILE:request>,$<TARGET_FILE:request_timing>,$<TARGET_FILE:kv_cache>,$<TARGET_FILE:block>,$<TARGET_FILE:block_hasher>,$<TARGET_FILE:provider_contract>,$<TARGET_FILE:prefix_cache>,$<TARGET_FILE:prefix_cache_journal>>")
  else()
    target_link_libraries(${test_target} PRIVATE
      "$<LINK_GROUP:RESCAN,xllm_server>")
  endif()
endforeach()
