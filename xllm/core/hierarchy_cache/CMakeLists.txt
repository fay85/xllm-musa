include(cc_library)

cc_library(
  NAME
    hierarchy_cache_coordinator
  HDRS
    hierarchy_cache_coordinator.h
  SRCS
    hierarchy_cache_coordinator.cpp
  DEPS
    :batch
    :block
    :common
    :config
    :kv_transfer_completion
    :prefix_cache
    :request
    :util
    glog::glog
)
target_link_libraries(hierarchy_cache_coordinator PRIVATE Folly::folly)
