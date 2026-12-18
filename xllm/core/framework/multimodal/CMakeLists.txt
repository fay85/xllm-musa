include(cc_library)

cc_library(
  NAME 
    multimodal
  HDRS
    mm_batch_data.h
    mm_codec.h
    ffmpeg/memory_media_writer.h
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
    dvpp/video_decoder.h
    ffmpeg/nv12_mp4_encoder.cpp
    ffmpeg/nv12_mp4_encoder.h)
  # Required by CANN acl/ops/acl_dvpp.h.
  set_property(SOURCE dvpp/video_decoder.cpp APPEND PROPERTY
    COMPILE_DEFINITIONS ENABLE_DVPP_INTERFACE)
  target_link_libraries(multimodal PUBLIC
    platform
    "$ENV{NPU_HOME_PATH}/lib64/libacl_dvpp.so"
    "$ENV{NPU_HOME_PATH}/lib64/libascendcl.so")

  find_library(DVPP_MPI_LIBRARY acl_dvpp_mpi HINTS "$ENV{ASCEND_HOME_PATH}/lib64" "$ENV{NPU_TOOLKIT_HOME}/lib64")
  find_path(DVPP_MPI_INCLUDE acl/dvpp/hi_dvpp.h HINTS "$ENV{ASCEND_HOME_PATH}/include" "$ENV{NPU_TOOLKIT_HOME}/include")
  if(DVPP_MPI_LIBRARY AND DVPP_MPI_INCLUDE)
    target_sources(multimodal PRIVATE dvpp/video_color_converter.cpp dvpp/video_color_converter.h)
    target_include_directories(multimodal PRIVATE ${DVPP_MPI_INCLUDE})
    target_compile_definitions(multimodal PUBLIC XLLM_HAS_DVPP_MPI)
    target_link_libraries(multimodal PUBLIC ${DVPP_MPI_LIBRARY})
  endif()
endif()

# Isolate the private, version-specific x264 hooks in an optional module.
# Only an explicit --target xllm_xvae_encoder builds this extension.
if(USE_NPU AND CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
  # --wrap needs the archives selected by FFmpeg, not a separate system x264.
  find_file(XVAE_X264_CONFIG x264_config.h PATHS ${FFMPEG_INCLUDE_DIRS} NO_DEFAULT_PATH NO_CACHE)
  if(XVAE_X264_CONFIG)
    file(STRINGS "${XVAE_X264_CONFIG}" XVAE_X264_VERSION
         REGEX "^#define[ \t]+X264_POINTVER[ \t]+\"0[.]164[.]3095\"")
  endif()

  if(XVAE_X264_VERSION AND FFMPEG_LIBRARIES MATCHES "/libavcodec[.]a(;|$)"
      AND FFMPEG_LIBRARIES MATCHES "/libx264[.]a(;|$)")
    add_library(xllm_xvae_encoder MODULE EXCLUDE_FROM_ALL
        ffmpeg/x264_lookahead.cpp ffmpeg/nv12_mp4_encoder.cpp)
    set_target_properties(xllm_xvae_encoder PROPERTIES PREFIX "" CXX_VISIBILITY_PRESET hidden)
    target_compile_options(xllm_xvae_encoder PRIVATE -ffunction-sections -fdata-sections)
    target_include_directories(xllm_xvae_encoder PRIVATE
        ${FFMPEG_INCLUDE_DIRS} "$ENV{PYTHON_INCLUDE_PATH}" $<TARGET_PROPERTY:multimodal,INCLUDE_DIRECTORIES>)
    target_link_directories(xllm_xvae_encoder PRIVATE "$ENV{LIBTORCH_ROOT}/lib")
    target_link_libraries(xllm_xvae_encoder PRIVATE
        torch torch_python glog::glog ${FFMPEG_LIBRARIES})
    target_link_options(xllm_xvae_encoder PRIVATE
        -Wl,--exclude-libs,ALL -Wl,--gc-sections -Wl,-Bsymbolic-functions
        -Wl,--wrap=x264_8_threadpool_init -Wl,--wrap=x264_8_threadpool_run
        -Wl,--wrap=x264_8_threadpool_wait -Wl,--wrap=x264_8_threadpool_delete)
  else()
    message(STATUS "Skipping xllm_xvae_encoder (requires static libavcodec and x264 0.164.3095)")
  endif()
endif()
