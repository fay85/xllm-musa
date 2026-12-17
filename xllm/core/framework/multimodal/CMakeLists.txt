include(cc_library)

cc_library(
  NAME 
    multimodal
  HDRS
    mm_batch_data.h
    mm_codec.h
    mm_data.h
    mm_data_item.h
    mm_visitor.h
    embedding_output.h
    mm_embedding_handler.h
    mm_handler.h
    mm_input.h
    mm_item_state.h
    mm_type.h
    embedding_span.h
  SRCS
    mm_batch_data.cpp
    mm_codec.cpp
    mm_data.cpp
    mm_data_item.cpp
    mm_visitor.cpp
    mm_embedding_handler.cpp
    mm_handler.cpp
    mm_input.cpp
    mm_type.cpp
  DEPS
    common
    util
    :config
    encoder_cache
    :processor_cache
    glog::glog
    OpenSSL::Crypto
    absl::strings
    absl::time
    proto::xllm_proto
    torch
    ${OpenCV_LIBS}
    ${FFMPEG_LIBRARIES}
)

if(USE_NPU)
  target_sources(multimodal PRIVATE
    dvpp_media_backend.cpp
    dvpp_media_backend.h
    dvpp/video_decoder.cpp
    dvpp/video_decoder.h)
  # Required by CANN acl/ops/acl_dvpp.h.
  set_property(SOURCE dvpp/video_decoder.cpp APPEND PROPERTY
    COMPILE_DEFINITIONS ENABLE_DVPP_INTERFACE)
  target_link_libraries(multimodal PUBLIC
    platform
    "$ENV{NPU_HOME_PATH}/lib64/libacl_dvpp.so"
    "$ENV{NPU_HOME_PATH}/lib64/libascendcl.so")
endif()
