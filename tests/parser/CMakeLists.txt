include(cc_test)

cc_test(
  CPU_ONLY
  NAME kimi_k3_reasoning_parser_test
  SRCS kimi_k3_reasoning_parser_test.cpp
  DEPS reasoning GTest::gtest_main
)

cc_test(
  CPU_ONLY
  NAME detector_registry_test
  SRCS detector_registry_test.cpp
  DEPS reasoning GTest::gtest_main
)
