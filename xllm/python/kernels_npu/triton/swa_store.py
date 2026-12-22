# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Batched decode SWA writes for plain BF16 cache rows on Ascend."""

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["capacity"])
def _store_rows(cache: tl.tensor, value: tl.tensor, slots: tl.tensor, capacity: tl.tensor, WIDTH: tl.constexpr) -> None:
    source = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + source).to(tl.int64)
    valid = (slot >= 0) & (slot < capacity)
    row = tl.where(valid, slot, 0)
    col = tl.arange(0, WIDTH)
    tl.store(cache + row * WIDTH + col, tl.load(value + source * WIDTH + col), valid)


def try_store_swa_rows(cache: torch.Tensor, slots: torch.Tensor, value: torch.Tensor) -> bool:
    """Write one row per request. Live physical slots must be distinct."""
    if not (
        cache.device == value.device == slots.device
        and cache.dtype == value.dtype == torch.bfloat16
        and 0 < slots.numel() <= 128
        and slots.is_contiguous()
        and slots.dtype in (torch.int32, torch.int64)
        and value.ndim >= 2
        and value.size(-1) == cache.size(-1) == 512
        and value.numel() == slots.numel() * 512
        and cache.numel() > 0
        and cache.is_contiguous()
        and value.is_contiguous()
        and torch_npu.get_npu_format(cache) in (-1, 0, 2)
        and torch_npu.get_npu_format(value) in (-1, 0, 2)
        and torch_npu.get_npu_format(slots) in (-1, 0, 2)
    ):
        return False
    _store_rows[(slots.numel(),)](cache, value, slots, cache.numel() // 512, WIDTH=512)
    return True
