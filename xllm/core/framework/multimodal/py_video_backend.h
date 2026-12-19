/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <pybind11/pybind11.h>
#include <torch/extension.h>

#ifdef USE_NPU
#ifdef XLLM_HAS_DVPP_MPI
#include "core/framework/multimodal/dvpp/video_color_converter.h"
#endif
#include "core/framework/multimodal/ffmpeg/nv12_mp4_encoder.h"
#endif

namespace xllm {

// Only the embedded Python runtime includes this adapter. Expose independent
// capabilities: host MP4 encoding works without device color conversion.
inline void bind_video_backend(pybind11::module_& runtime) {
  namespace py = pybind11;
  auto backend = runtime.def_submodule("video_backend");
#ifdef USE_NPU
  using Release = py::call_guard<py::gil_scoped_release>;
  py::class_<Nv12Mp4Encoder>(backend, "Encoder")
      .def(py::init<int32_t, int32_t, int32_t, int32_t>())
      .def_static("convert_rgb", &Nv12Mp4Encoder::convert_rgb, Release())
      .def("append", &Nv12Mp4Encoder::append, Release())
      .def("write_audio", &Nv12Mp4Encoder::write_audio, Release())
      .def("finish", &Nv12Mp4Encoder::finish, Release());
#else
  backend.attr("Encoder") = py::none();
#endif
#if defined(USE_NPU) && defined(XLLM_HAS_DVPP_MPI)
  py::class_<VideoFrameConverter>(backend, "ColorConverter")
      .def(py::init(&VideoFrameConverter::create))
      .def("convert", &VideoFrameConverter::convert, Release());
#else
  backend.attr("ColorConverter") = py::none();
#endif
}

}  // namespace xllm
