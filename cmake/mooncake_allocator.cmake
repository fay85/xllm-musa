# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

function(xllm_configure_mooncake_allocator)
  if(NOT TARGET cachelib_memory_allocator OR NOT TARGET Folly::folly)
    return()
  endif()

  # Standalone Mooncake uses fallback Folly/fmt headers. xLLM has real Folly;
  # marking the fallback SYSTEM still leaves ordering-dependent shadowing.
  foreach(include_property INCLUDE_DIRECTORIES INTERFACE_INCLUDE_DIRECTORIES
                           INTERFACE_SYSTEM_INCLUDE_DIRECTORIES)
    get_target_property(allocator_includes cachelib_memory_allocator
                        ${include_property})
    if(allocator_includes)
      list(FILTER allocator_includes EXCLUDE
           REGEX "/cachelib_memory_allocator/(include|fake_include)$")
      set_property(TARGET cachelib_memory_allocator PROPERTY ${include_property}
                   "${allocator_includes}")
    endif()
  endforeach()
  target_link_libraries(cachelib_memory_allocator PUBLIC Folly::folly
                                                        PRIVATE glog::glog)
endfunction()
