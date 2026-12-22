include(cc_library)

cc_library(
  NAME 
    common
  HDRS
    bounded_retry.h
    constants.h
    control_plane_status.h
    etcd_channel.h
    etcd_client.h
    etcd_watch_stream.h
    etcd_member_lease.h
    etcd_schema.h
    registration_lifecycle.h
    global_flags.h
    instance_name.h
    instance_role_util.h
    macros.h
    message.h
    metrics.h
    $<$<BOOL:${USE_NPU}>:mspti_helper.h>
    options.h
    public_error.h
    rate_limiter.h
    store_probe_types.h
    types.h
    device_monitor.h
    version_singleton.h
    flash_comm1_context.h
  SRCS
    etcd_client.cpp
    metrics.cpp
    $<$<BOOL:${USE_NPU}>:mspti_helper.cpp>
    options.cpp
    public_error.cpp
    rate_limiter.cpp
    device_monitor.cpp
    flash_comm1_context.cpp
  DEPS
    :config
    util
    parallel_state
    absl::random_random
    absl::strings
    torch
    $<$<BOOL:${USE_NPU}>:torch_npu>
    $<$<BOOL:${USE_CUDA}>:CUDA::cudart>
    $<$<BOOL:${USE_MSPTI}>:mspti>
    $<$<BOOL:${USE_NPU}>:ms_tools_ext>
    Boost::serialization
    cpprest
    etcd-cpp-api
    $<$<BOOL:${USE_MLU}>:torch_mlu>
    $<$<BOOL:${USE_MUSA}>:torch_musa>
)

target_link_libraries(common PRIVATE OpenSSL::SSL OpenSSL::Crypto protobuf::libprotobuf)
target_include_directories(common PRIVATE
  ${CMAKE_BINARY_DIR}/third_party/etcd_cpp_apiv3/proto/gen
  ${CMAKE_BINARY_DIR}/third_party/etcd_cpp_apiv3/proto/gen/proto)
target_compile_definitions(common PRIVATE WITH_GRPC_CHANNEL_CLASS)
target_link_libraries(common PRIVATE gRPC::grpc++)
add_dependencies(common brpc-static protobuf_generates)
