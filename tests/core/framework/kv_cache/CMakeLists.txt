include(cc_test)

cc_test(
  NAME
    draft_sliding_window_cache_test
  CPU_ONLY
  SRCS
    draft_sliding_window_cache_test.cpp
  DEPS
    :kv_cache
    :runtime
    GTest::gtest_main
)
target_link_libraries(draft_sliding_window_cache_test
                      PUBLIC
                      Python::Python
                      $<$<BOOL:${USE_NPU}>:ascendcl>
                      $<$<BOOL:${USE_NPU}>:hccl>
                      $<$<BOOL:${USE_NPU}>:c_sec>
                      $<$<BOOL:${USE_NPU}>:nnopbase>)

set(cache_layout_builder_test_sources cache_layout_builder_test.cpp)
if(USE_NPU OR USE_MLU)
  list(APPEND cache_layout_builder_test_sources
    cache_layout_builder_hybrid_mla_test.cpp)
endif()

cc_test(
  NAME
    cache_layout_builder_test
  GROUPED
  CPU_ONLY
  SRCS
    ${cache_layout_builder_test_sources}
  DEPS
    :common_layers
    :kv_cache
    :kv_cache_transfer
    GTest::gtest_main
)
target_link_libraries(cache_layout_builder_test
                      PUBLIC
                      Python::Python
                      $<$<BOOL:${USE_NPU}>:ascendcl>
                      $<$<BOOL:${USE_NPU}>:hccl>
                      $<$<BOOL:${USE_NPU}>:c_sec>
                      $<$<BOOL:${USE_NPU}>:nnopbase>)

cc_test(
  NAME
    kv_cache_estimation_test
  GROUPED
  CPU_ONLY
  SRCS
    kv_cache_estimation_test.cpp
  DEPS
    :kv_cache_estimation
    GTest::gtest_main
)
target_link_libraries(kv_cache_estimation_test
                      PUBLIC
                      Python::Python
                      $<$<BOOL:${USE_NPU}>:ascendcl>
                      $<$<BOOL:${USE_NPU}>:hccl>
                      $<$<BOOL:${USE_NPU}>:c_sec>
                      $<$<BOOL:${USE_NPU}>:nnopbase>)

cc_test(
  NAME
    kv_cache_test
  GROUPED
  SRCS
    kv_cache_test.cpp
  DEPS
    :kv_cache
    GTest::gtest_main
)
target_link_libraries(kv_cache_test
                      PUBLIC
                      Python::Python
                      $<$<BOOL:${USE_NPU}>:ascendcl>
                      $<$<BOOL:${USE_NPU}>:hccl>
                      $<$<BOOL:${USE_NPU}>:c_sec>
                      $<$<BOOL:${USE_NPU}>:nnopbase>)

cc_test(
  NAME
    host_cache_shared_arena_test
  CPU_ONLY
  SRCS
    host_cache_shared_arena_test.cpp
  DEPS
    :kv_cache
    GTest::gtest_main
)
target_link_libraries(host_cache_shared_arena_test
                      PUBLIC
                      Python::Python
                      $<$<BOOL:${USE_NPU}>:ascendcl>
                      $<$<BOOL:${USE_NPU}>:hccl>
                      $<$<BOOL:${USE_NPU}>:c_sec>
                      $<$<BOOL:${USE_NPU}>:nnopbase>)
set_tests_properties(
  HostCacheSharedArenaTest.CanonicalRanksShareSlotContents
  HostCacheSharedArenaTest.LastProcessReleasesNameAfterCreatorExits
  PROPERTIES RESOURCE_LOCK host_cache_shared_arena)

cc_test(
  NAME
    linear_state_restore_test
  GROUPED
  CPU_ONLY
  SRCS
    linear_state_restore_test.cpp
  DEPS
    :linear_state_restore
    GTest::gtest_main
)
target_link_libraries(linear_state_restore_test PUBLIC Python::Python)
