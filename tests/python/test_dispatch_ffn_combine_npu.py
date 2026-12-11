# Copyright 2026 The xLLM Authors.
#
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

"""Native masked dispatch A/B; requires an installed NPU build and two free devices.

PYTHONPATH=. torchrun --standalone --nproc-per-node=2 tests/python/test_dispatch_ffn_combine_npu.py
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

if __name__ != "__main__":
    pytest.skip("run via torchrun on two free NPU devices", allow_module_level=True)

import torch_npu  # noqa: F401 - registers the NPU device type

from tests.python.nz_test_utils import as_nz, init_hccl
from xllm import xllm_export  # noqa: F401 - loads the native xllm_ops registrations
from xllm.python.kernels_npu.moe import dispatch_ffn_combine, has_dispatch_ffn_combine


@torch.inference_mode()
def _compare_masked_dispatch() -> None:
    rank, world, local_rank = init_hccl()
    try:
        assert world == 2
        assert has_dispatch_ffn_combine(), "the installed build must provide DispatchFFNCombine"
        device = torch.device(f"npu:{local_rank}")
        # Initialize the HCCL communicator before retrieving its native name.
        dist.all_reduce(torch.ones(1, device=device))
        group = dist.group.WORLD._get_backend(device).get_hccl_comm_name(local_rank)
        torch.manual_seed(2026 + rank)
        rows, hidden, intermediate, experts, topk = 64, 1024, 512, 8, 8
        x = torch.randn(rows, hidden, dtype=torch.bfloat16).to(device)
        w1 = as_nz(torch.randint(-8, 8, (experts, hidden, 2 * intermediate), dtype=torch.int8).to(device))
        w2 = as_nz(torch.randint(-8, 8, (experts, intermediate, hidden), dtype=torch.int8).to(device))
        s1 = torch.full((experts, 2 * intermediate), 0.01).view(torch.int32).to(torch.int64).to(device)
        s2 = torch.full((experts, hidden), 0.01).view(torch.int32).to(torch.int64).to(device)
        probs = torch.full((rows, topk), 1 / topk, device=device, dtype=torch.float32)
        # All valid assignments go to receiver rank 1; that peer has only
        # dummy source rows. Use an odd active count to exercise EP alignment.
        active_rows = 31
        mask = torch.arange(rows, device=device) < (active_rows if rank == 0 else 0)
        ids = torch.arange(experts, 2 * experts, dtype=torch.int32, device=device).repeat(rows, 1)
        old_cap = rows * world * topk
        new_cap = 32 * topk
        ref = dispatch_ffn_combine(x, ids.clone(), probs, w1, w2, s1, s2, mask, group, old_cap, 0.0)
        torch.npu.synchronize()
        out = dispatch_ffn_combine(x, ids.clone(), probs, w1, w2, s1, s2, mask, group, new_cap, 0.0)
        torch.npu.synchronize()
        if rank == 0:
            expected = ref[:active_rows].cpu().float()
            assert torch.count_nonzero(expected).item() > 0
            torch.testing.assert_close(out[:active_rows].cpu().float(), expected, rtol=0.015625, atol=0.001)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _compare_masked_dispatch()
