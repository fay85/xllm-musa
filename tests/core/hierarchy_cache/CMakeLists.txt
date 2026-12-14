include(cc_test)

cc_test(
  NAME
    hierarchy_cache_coordinator_test
  CPU_ONLY
  SRCS
    hierarchy_cache_coordinator_test.cpp
  DEPS
    :hierarchy_cache_coordinator
    :batch
    :block
    :config
    :request
    GTest::gtest_main
)
if(USE_NPU)
  target_link_libraries(hierarchy_cache_coordinator_test PRIVATE
    Python::Python Folly::folly OpenSSL::SSL OpenSSL::Crypto
    protobuf::libprotobuf c_sec :xllm_server)
  add_dependencies(hierarchy_cache_coordinator_test brpc-static)
endif()
