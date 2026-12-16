include(cc_test)

cc_test(
  NAME
    request_observation_collector_test
  CPU_ONLY
  GROUPED
  SRCS
    request_observation_collector_test.cpp
  DEPS
    :observability
    proto::xllm_proto
    GTest::gtest_main
)
