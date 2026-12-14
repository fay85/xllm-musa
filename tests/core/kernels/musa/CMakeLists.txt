include(cc_test)

# The indexer caches its dispatch flags on first use.
cc_test(
  NAME deepseek_v41_indexer_topk_test
  SRCS deepseek_v41_indexer_topk_test.cpp
  DEPS :cuda_kernels torch_musa GTest::gtest_main glog::glog
  ENVIRONMENT "XLLM_DSV41_W5Q_MULTIBLOCK_SELECT=1"
              "XLLM_DSV41_W6D_MB_SELECT_MAX_Q=16"
              "XLLM_DSV41_W5Z2_FUSED3_SELECT=1"
              "XLLM_DSV41_W9G_SELECT_NOSORT=0"
  RUN_SERIAL
)

cc_test(
  NAME musa_ops_api_test
  SRCS ops_api_test.cpp
  DEPS :kernels :platform :config torch_musa GTest::gtest_main glog::glog
  RUN_SERIAL
)
target_link_libraries(musa_ops_api_test PRIVATE
  "$<LINK_GROUP:RESCAN,platform,config,util>")

cc_test(
  NAME musa_moe_test
  SRCS moe_test.cpp
  DEPS :cuda_kernels :platform :config torch_musa GTest::gtest_main glog::glog
  ENVIRONMENT "FLASHINFER_OPS_PATH=$<TARGET_FILE_DIR:xllm>/musa_ops"
  RUN_SERIAL
)
target_link_libraries(musa_moe_test PRIVATE
  "$<LINK_GROUP:RESCAN,platform,config,util>")

cc_test(
  NAME musa_gdn_test
  SRCS gdn_test.cpp
  DEPS :cuda_kernels :platform :config torch_musa GTest::gtest_main glog::glog
  ENVIRONMENT "FLASHINFER_OPS_PATH=$<TARGET_FILE_DIR:xllm>/musa_ops"
  RUN_SERIAL
)
target_link_libraries(musa_gdn_test PRIVATE
  "$<LINK_GROUP:RESCAN,platform,config,util>")

cc_test(
  NAME musa_ops_bundle_test
  SRCS ops_bundle_test.cpp
  DEPS :cuda_kernels :platform :config torch_musa GTest::gtest_main glog::glog
  ENVIRONMENT "FLASHINFER_OPS_PATH=$<TARGET_FILE_DIR:xllm>/musa_ops"
  CPU_ONLY
)
target_link_libraries(musa_ops_bundle_test PRIVATE
  "$<LINK_GROUP:RESCAN,platform,config,util>")

cc_test(
  NAME musa_rope_test
  SRCS rope_test.cpp
  DEPS :kernels :platform :config torch_musa GTest::gtest_main glog::glog
  RUN_SERIAL
)
target_link_libraries(musa_rope_test PRIVATE
  "$<LINK_GROUP:RESCAN,platform,config,util>")
