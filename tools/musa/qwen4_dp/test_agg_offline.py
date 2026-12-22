#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks. No engine imports, model calls, or sockets."""

import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from serve_agg import _parse_args, _profile
import unittest

from smoke_agg import _evidence, _inputs, _parse

HERE = Path(__file__).resolve().parent


class OfflineChecks(unittest.TestCase):
    def test_plans(self) -> None:
        for n in (4, 8):
            gpus = ",".join(map(str, range(n)))
            with patch(
                "sys.argv",
                ["serve_agg.py", "--dry-run", "--host", "127.0.0.1", "--gpus", gpus],
            ):
                profile = _profile(_parse_args())
            self.assertEqual(len(profile["engines"]), n)
            ports = set()
            for engine in profile["engines"]:
                self.assertFalse(ports & {engine["port"], engine["master"]})
                ports.update([engine["port"], engine["master"]])
                self.assertEqual(
                    engine["env"]["MUSA_VISIBLE_DEVICES"], str(engine["gpu"])
                )
                self.assertTrue(
                    {
                        "--enable_disagg_pd=false",
                        "--instance_role=DEFAULT",
                        "--enable_prefix_cache=true",
                        "--backend=vlm",
                        "--num_speculative_tokens=2",
                        "--dp_size=1",
                    }.issubset(engine["command"])
                )
                self.assertFalse(any("etcd" in arg for arg in engine["command"]))

    def test_input(self) -> None:
        cases = _inputs("Qwen4-35B-A3B-FP8", "test")
        self.assertEqual(len(cases), 3)
        blue, green, red = [body["messages"][0]["content"] for _, body in cases]
        self.assertEqual(blue[:-4], green[:-5])
        self.assertTrue(red[0]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_responses(self) -> None:
        normal = dict(
            id="foo",
            choices=[dict(message=dict(content="BLUE"), finish_reason="stop")],
            usage=dict(prompt_tokens=28257, completion_tokens=2),
        )
        self.assertEqual(_parse(json.dumps(normal).encode(), False)["content"], "BLUE")
        frames = [
            dict(id="foo", choices=[dict(delta=dict(content="GREEN"))]),
            dict(id="foo", choices=[dict(delta={}, finish_reason="stop")]),
            dict(
                id="foo",
                usage=dict(
                    prompt_tokens=28257,
                    completion_tokens=2,
                    prompt_tokens_details=dict(cached_tokens=28224),
                ),
            ),
        ]
        raw = "".join("data: " + json.dumps(f) + "\n\n" for f in frames).encode()
        with self.assertRaises(ValueError):
            _parse(raw, True)
        self.assertEqual(_parse(raw + b"data: [DONE]\n\n", True)["cached"], 28224)

    def test_evidence(self) -> None:
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            log = Path(directory) / "engine.log"
            lines = (
                "Master init options: Options: [instance_role: DEFAULT, enable_disagg_pd: 0, "
                "enable_service_routing: 0, enable_prefix_cache: 1, backend: vlm, num_speculative_tokens: 2, "
                "speculative_algorithm: MTP, enable_prefill_piecewise_graph: 1, nnodes: 1]\n"
                "request.cpp:161] request_id: abc, speculative_proposed_tokens: 4, speculative_accepted_tokens: 2\n"
            )
            log.write_text(lines)
            self.assertEqual(_evidence(log, [{"request_id": "abc"}])["errors"], [])
            log.write_text(lines + "[Mooncake][PDTransfer] direction=pull\n")
            self.assertIn(
                "PD_transfer_seen", _evidence(log, [{"request_id": "abc"}])["errors"]
            )


if __name__ == "__main__":
    unittest.main()
