include(cc_binary)

cc_binary(
  NAME 
    spawn_worker
  HDRS
    spawn_worker_protocol.h
    spawn_worker_server.h
  SRCS
    spawn_worker_server.cpp
    spawn_worker_server_process.cpp
  DEPS
    :distributed_runtime
)

# torch_musa registers the mapped CUDA/PrivateUse1 backend during dynamic
# loading. Keep it as a direct dependency so spawned workers load it before
# libtorch_cpu, just as the main xllm executable does. This removes the need
# for an external LD_PRELOAD on clean service launches.
if(USE_MUSA OR XLLM_TORCH_MUSA)
  target_link_libraries(spawn_worker PRIVATE musa_python)
  # The MUSA Python bridge exposes a transitive -ltorch_python dependency.
  # TorchConfig gives the absolute library path to the main target, but the
  # cc_binary helper emits the short name for this executable; add the Torch
  # library directory explicitly for standalone worker linking.
  target_link_directories(spawn_worker PRIVATE "${TORCH_INSTALL_PREFIX}/lib")
endif()

add_dependencies(export_module spawn_worker)
