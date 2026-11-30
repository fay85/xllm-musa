include(cc_test)

cc_test(
  NAME
    deepseek_v4_rotary_embedding_test
  SRCS
    deepseek_v4_rotary_embedding_test.cpp
  DEPS
    :common_layers
    glog::glog
    torch
    GTest::gtest_main
)

if(USE_CUDA)
  add_subdirectory(cuda)
endif()

if(USE_MLU)
  add_subdirectory(mlu)
endif()

if(USE_NPU)
  add_subdirectory(npu_torch)
endif()

if(USE_DCU)
  add_subdirectory(dcu)
endif()
