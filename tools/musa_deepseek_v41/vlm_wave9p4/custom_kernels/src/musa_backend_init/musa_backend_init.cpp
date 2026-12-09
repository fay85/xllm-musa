/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
 */

#include <c10/core/DeviceType.h>
#include <c10/util/Exception.h>
#include <torch_musa/csrc/core/MUSAHooksInterface.h>

namespace {

__attribute__((constructor)) void initialize_musa_backend() {
  if (!c10::is_privateuse1_backend_registered()) {
    c10::register_privateuse1_backend("musa");
  }
  TORCH_CHECK(c10::get_privateuse1_backend() == "musa",
              "The PrivateUse1 backend must be registered as musa");
  TORCH_CHECK(at::detail::getMUSAHooks().hasMUSA(),
              "Torch-MUSA native hooks are unavailable");
}

}  // namespace
