#include <torch/all.h>
#include <torch/library.h>

#include <cstdint>
#include <tuple>
#include <vector>

using fptr_t = int64_t;

fptr_t init_custom_ar(const std::vector<fptr_t>& fake_ipc_ptrs,
                      torch::Tensor& rank_data,
                      int64_t rank,
                      bool fully_connected);
void all_reduce(fptr_t _fa,
                torch::Tensor& inp,
                torch::Tensor& out,
                fptr_t _reg_buffer,
                int64_t reg_buffer_sz_bytes);
void dispose(fptr_t _fa);
void set_algorithm(fptr_t _fa, int64_t algorithm);
int64_t meta_size();
void register_buffer(fptr_t _fa, const std::vector<fptr_t>& fake_ipc_ptrs);
std::tuple<std::vector<int64_t>, std::vector<int64_t>>
get_graph_buffer_ipc_meta(fptr_t _fa);
void register_graph_buffers(
    fptr_t _fa,
    const std::vector<std::vector<int64_t>>& handles,
    const std::vector<std::vector<int64_t>>& offsets);
std::tuple<fptr_t, torch::Tensor> allocate_shared_buffer_and_handle(
    int64_t size);
fptr_t open_mem_handle(torch::Tensor& mem_handle);
void free_shared_buffer(fptr_t buffer);

TORCH_LIBRARY_FRAGMENT(_C_custom_ar, custom_ar) {
  custom_ar.def(
      "init_custom_ar(int[] ipc_tensors, Tensor rank_data, "
      "int rank, bool fully_connected) -> int");
  custom_ar.def(
      "all_reduce(int fa, Tensor inp, Tensor! out, int reg_buffer, "
      "int reg_buffer_sz_bytes) -> ()");
  custom_ar.def("dispose(int fa) -> ()");
  custom_ar.def("set_algorithm(int fa, int algorithm) -> ()");
  custom_ar.def("meta_size() -> int");
  custom_ar.def("register_buffer(int fa, int[] ipc_tensors) -> ()");
  custom_ar.def("get_graph_buffer_ipc_meta(int fa) -> (int[], int[])");
  custom_ar.def(
      "register_graph_buffers(int fa, int[][] handles, int[][] offsets) -> ()");
  custom_ar.def("allocate_shared_buffer_and_handle(int size) -> (int, Tensor)");
  custom_ar.def("open_mem_handle(Tensor mem_handle) -> int");
  custom_ar.def("free_shared_buffer(int ptr) -> ()");
}

TORCH_LIBRARY_IMPL(_C_custom_ar, PrivateUse1, custom_ar) {
  custom_ar.impl("init_custom_ar", &init_custom_ar);
  custom_ar.impl("all_reduce", &all_reduce);
}

TORCH_LIBRARY_IMPL(_C_custom_ar, CPU, custom_ar) {
  custom_ar.impl("open_mem_handle", &open_mem_handle);
}

TORCH_LIBRARY_IMPL(_C_custom_ar, CompositeExplicitAutograd, custom_ar) {
  custom_ar.impl("dispose", &dispose);
  custom_ar.impl("set_algorithm", &set_algorithm);
  custom_ar.impl("meta_size", &meta_size);
  custom_ar.impl("register_buffer", &register_buffer);
  custom_ar.impl("get_graph_buffer_ipc_meta", &get_graph_buffer_ipc_meta);
  custom_ar.impl("register_graph_buffers", &register_graph_buffers);
  custom_ar.impl("allocate_shared_buffer_and_handle",
                 &allocate_shared_buffer_and_handle);
  custom_ar.impl("free_shared_buffer", &free_shared_buffer);
}
