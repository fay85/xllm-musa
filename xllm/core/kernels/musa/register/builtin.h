/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

namespace torch {
class Library;
}

namespace xllm {

void register_attention_schemas(torch::Library& m);
void register_attention_musa(torch::Library& m);
void register_gdn_schemas(torch::Library& m);
void register_gdn_musa(torch::Library& m);
void register_moe_schemas(torch::Library& m);
void register_moe_musa(torch::Library& m);
void register_normalization_schemas(torch::Library& m);
void register_normalization_musa(torch::Library& m);
void register_collectives_schemas(torch::Library& m);
void register_collectives_musa(torch::Library& m);
void register_collectives_composite(torch::Library& m);
void register_gemm_schemas(torch::Library& m);
void register_gemm_musa(torch::Library& m);
void register_graph_metadata_schemas(torch::Library& m);
void register_graph_metadata_musa(torch::Library& m);

}  // namespace xllm
