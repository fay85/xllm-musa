#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License").
"""Run in a disposable container with a fresh Master and standalone storage client.

python tests/store_client_restart_test.py http://127.0.0.1:8000 ./xllm <server flags>
The standalone client intentionally survives server restarts until container exit.
"""

import os
import re
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import requests


def replay(endpoint: str, command: list[str], log: Path, op: str) -> str:
    with ExitStack() as stack:
        output = stack.enter_context(log.open("w"))
        env = dict(os.environ, GLOG_logtostderr="1")
        server = stack.enter_context(subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT))
        stack.callback(server.terminate)
        session = stack.enter_context(requests.Session())
        session.trust_env = False

        def wait_for(pattern: str) -> None:
            for _ in range(480 if pattern.startswith("Application") else 60):
                if server.poll() is not None:
                    break
                if re.search(pattern, log.read_text(errors="replace")):
                    return
                time.sleep(1)
            raise AssertionError(f"Missing {pattern}\n{log.read_text(errors='replace')[-4000:]}")

        wait_for("Application startup complete")
        model = session.get(f"{endpoint}/v1/models", timeout=15).json()["data"][0]["id"]
        body = dict(model=model, prompt=" blue" * 857, temperature=0, max_tokens=8)
        reply = session.post(f"{endpoint}/v1/completions", json=body, timeout=180)
        reply.raise_for_status()
        wait_for(rf"store_sdk_end op={op} keys=([1-9]\d*) sdk_returned=1 successful_keys=\1\b")
        if op == "get":
            assert reply.json()["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
        return reply.json()["choices"][0]["text"]


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        first, second = Path(directory) / "first", Path(directory) / "second"
        endpoint, *command = sys.argv[1:]
        expected = replay(endpoint, command, first, "put")
        actual = replay(endpoint, command, second, "get")
        assert actual == expected
        for log in (first, second):
            assert "local_segment_bytes=0" in log.read_text(errors="replace")
