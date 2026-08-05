#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import argparse
import fcntl
import os
import signal
import threading

import torch
import torch_musa  # noqa: F401 - registers the MUSA backend with torch.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Keep lightweight allocations alive on selected MUSA devices."
    )
    parser.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--mib-per-device", type=int, default=64)
    parser.add_argument(
        "--lock-file",
        action="append",
        default=[],
        help="Nonblocking exclusive lock to hold for the process lifetime; repeatable.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device_ids = [int(value) for value in args.devices.split(",")]
    if not device_ids or args.mib_per_device <= 0:
        raise ValueError("devices must be non-empty and MiB per device must be positive")

    lock_files = []
    for lock_path in args.lock_file:
        parent = os.path.dirname(os.path.abspath(lock_path))
        os.makedirs(parent, exist_ok=True)
        lock_file = open(lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock_file.close()
            raise RuntimeError(f"lock is already held: {lock_path}") from exc
        lock_files.append(lock_file)

    allocations = []
    allocation_bytes = args.mib_per_device * 1024 * 1024
    for device_id in device_ids:
        tensor = torch.empty(
            allocation_bytes,
            dtype=torch.uint8,
            device=torch.device(f"musa:{device_id}"),
        )
        tensor.zero_()
        allocations.append(tensor)
    for device_id in device_ids:
        torch.musa.synchronize(device_id)

    stop_event = threading.Event()

    def stop(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    print(
        f"holding MUSA devices {device_ids}, {args.mib_per_device} MiB each, "
        f"locks={args.lock_file}",
        flush=True,
    )
    while not stop_event.wait(timeout=60):
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
