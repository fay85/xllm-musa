#!/usr/bin/env python3
"""Reserve MUSA device memory so experiment GPUs remain unavailable to jobs."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from typing import Any


GIB = 1024**3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hold memory on selected physical MUSA devices until stopped."
    )
    parser.add_argument(
        "--physical-devices",
        default="4,5,6,7",
        help="Comma-separated physical MUSA device ids (default: 4,5,6,7).",
    )
    parser.add_argument(
        "--reserve-gib",
        type=float,
        default=70.0,
        help="Memory to reserve on each device in GiB (default: 70).",
    )
    parser.add_argument(
        "--chunk-gib",
        type=float,
        default=1.0,
        help="Allocation chunk size in GiB (default: 1).",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> list[str]:
    devices = [item.strip() for item in args.physical_devices.split(",")]
    if not devices or any(not item.isdigit() for item in devices):
        raise ValueError("--physical-devices must be a comma-separated id list")
    if args.reserve_gib <= 0:
        raise ValueError("--reserve-gib must be positive")
    if args.chunk_gib <= 0 or args.chunk_gib > args.reserve_gib:
        raise ValueError("--chunk-gib must be positive and <= --reserve-gib")
    return devices


def reserve_device_memory(
    torch: Any,
    logical_device: int,
    target_bytes: int,
    chunk_bytes: int,
) -> tuple[list[Any], int]:
    allocations: list[Any] = []
    reserved_bytes = 0
    device = f"musa:{logical_device}"
    torch.musa.set_device(logical_device)

    while reserved_bytes < target_bytes:
        allocation_bytes = min(chunk_bytes, target_bytes - reserved_bytes)
        try:
            allocation = torch.empty(
                allocation_bytes, dtype=torch.uint8, device=device
            )
            # The MUSA allocator can reserve virtual address space lazily.
            # Touch every byte so mthreads-gmi reflects committed device
            # memory and another workload cannot reuse the physical pages.
            allocation.zero_()
            allocations.append(allocation)
        except RuntimeError as error:
            print(
                f"WARNING logical_device={logical_device} allocation stopped "
                f"at {reserved_bytes / GIB:.2f} GiB: {error}",
                flush=True,
            )
            break
        reserved_bytes += allocation_bytes

    torch.musa.synchronize(logical_device)
    return allocations, reserved_bytes


def main() -> int:
    args = parse_args()
    try:
        physical_devices = validate_args(args)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    # torch_musa reads visibility during import, so configure it first. This is
    # process-local and does not modify the caller's environment.
    os.environ["MUSA_VISIBLE_DEVICES"] = ",".join(physical_devices)

    try:
        import torch
        import torch_musa  # noqa: F401
    except ImportError as error:
        print(f"ERROR: failed to import torch/torch_musa: {error}", file=sys.stderr)
        return 1

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        print("ERROR: MUSA is not available", file=sys.stderr)
        return 1
    if torch.musa.device_count() != len(physical_devices):
        print(
            "ERROR: visible MUSA device count does not match --physical-devices: "
            f"visible={torch.musa.device_count()} requested={len(physical_devices)}",
            file=sys.stderr,
        )
        return 1

    target_bytes = int(args.reserve_gib * GIB)
    chunk_bytes = max(int(args.chunk_gib * GIB), 1)
    all_allocations: list[list[Any]] = []
    stop_event = threading.Event()

    def request_stop(signum: int, _frame: Any) -> None:
        print(f"STOP signal={signum}", flush=True)
        stop_event.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    for logical_device, physical_device in enumerate(physical_devices):
        allocations, reserved_bytes = reserve_device_memory(
            torch, logical_device, target_bytes, chunk_bytes
        )
        all_allocations.append(allocations)
        print(
            f"RESERVED physical={physical_device} logical={logical_device} "
            f"bytes={reserved_bytes} gib={reserved_bytes / GIB:.2f}",
            flush=True,
        )
        if reserved_bytes == 0:
            print(
                f"ERROR: failed to reserve memory on physical device {physical_device}",
                file=sys.stderr,
            )
            return 1

    print(
        f"READY pid={os.getpid()} physical_devices={','.join(physical_devices)} "
        f"target_gib_per_device={args.reserve_gib:.2f}",
        flush=True,
    )

    while not stop_event.wait(timeout=30.0):
        print(f"HEARTBEAT pid={os.getpid()} time={int(time.time())}", flush=True)

    all_allocations.clear()
    for logical_device in range(len(physical_devices)):
        torch.musa.set_device(logical_device)
        torch.musa.empty_cache()
    print("RELEASED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
