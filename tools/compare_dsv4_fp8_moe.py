#!/usr/bin/env python3
"""Capture and compare deterministic FP8 MoE math responses."""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any


PROMPT = "等式：9 + 8 = 17。请只输出等号右侧的结果数字。"


def request(url: str, model: str, timeout: float) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 2,
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": 5,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=True).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as response:
        body = json.load(response)
    choice = body["choices"][0]
    return {
        "latency_s": round(time.perf_counter() - started, 4),
        "content": choice["message"]["content"],
        "logprobs": choice.get("logprobs", {}),
        "usage": body.get("usage", {}),
    }


def first_distribution(capture: dict[str, Any]) -> dict[int, float]:
    content = capture.get("logprobs", {}).get("content", [])
    if not content:
        return {}
    return {
        int(item["token_id"]): float(item["logprob"])
        for item in content[0].get("top_logprobs", [])
    }


def capture(args: argparse.Namespace) -> int:
    result = request(args.url, args.model, args.timeout)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {output}")
    return 0 if result["content"].strip() == "17" else 1


def compare(args: argparse.Namespace) -> int:
    optimized = json.loads(Path(args.optimized).read_text())
    reference = json.loads(Path(args.reference).read_text())
    optimized_dist = first_distribution(optimized)
    reference_dist = first_distribution(reference)
    shared = sorted(set(optimized_dist) & set(reference_dist))
    max_logprob_delta = max(
        (abs(optimized_dist[token] - reference_dist[token]) for token in shared),
        default=math.inf,
    )
    optimized_top = max(optimized_dist, key=optimized_dist.get, default=-1)
    reference_top = max(reference_dist, key=reference_dist.get, default=-1)
    passed = (
        optimized.get("content") == reference.get("content") == "17"
        and optimized_top == reference_top
        and max_logprob_delta <= args.max_logprob_delta
    )
    report = {
        "passed": passed,
        "optimized_content": optimized.get("content", ""),
        "reference_content": reference.get("content", ""),
        "optimized_top_token_id": optimized_top,
        "reference_top_token_id": reference_top,
        "shared_top_tokens": shared,
        "max_logprob_delta": max_logprob_delta,
        "threshold": args.max_logprob_delta,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    capture_parser = subparsers.add_parser("capture")
    capture_parser.add_argument("--url", required=True)
    capture_parser.add_argument("--model", default="DeepSeek-V4-Flash")
    capture_parser.add_argument("--timeout", type=float, default=300.0)
    capture_parser.add_argument("--output", required=True)
    capture_parser.set_defaults(func=capture)

    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--optimized", required=True)
    compare_parser.add_argument("--reference", required=True)
    compare_parser.add_argument("--max-logprob-delta", type=float, default=2.0)
    compare_parser.set_defaults(func=compare)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
