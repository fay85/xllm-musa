include(cc_test)

cc_test(
  NAME
    lora_runtime_contract_test
  CPU_ONLY
  SRCS
    lora_runtime_contract_test.cpp
  DEPS
    :xllm_server
    GTest::gtest_main
)
target_link_libraries(lora_runtime_contract_test PRIVATE
  "$<LINK_GROUP:RESCAN,xllm_server>")
