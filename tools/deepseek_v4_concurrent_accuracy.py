#!/usr/bin/env python3
"""Concurrent long-context accuracy smoke for xLLM DeepSeek-V4 serving."""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from deepseek_v4_flash_accuracy_cases import (
    AccuracyCase,
    long_retrieval_prompt,
    request_case,
)


def build_concurrent_cases() -> tuple[AccuracyCase, AccuracyCase]:
    prompt_7429 = long_retrieval_prompt()
    prompt_2718 = prompt_7429.replace("7429", "2718")
    return (
        AccuracyCase(
            name="concurrent_long_retrieval_7429",
            prompt=prompt_7429,
            max_tokens=32,
            expected_all=("7429",),
            canonical="7429",
            description="concurrent long-context retrieval A",
        ),
        AccuracyCase(
            name="concurrent_long_retrieval_2718",
            prompt=prompt_2718,
            max_tokens=32,
            expected_all=("2718",),
            canonical="2718",
            description="concurrent long-context retrieval B",
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8033/v1/chat/completions")
    parser.add_argument("--model", default="DeepSeek-V4-Flash")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.repeat <= 0:
        raise SystemExit("--repeat must be positive")

    all_results: list[dict[str, object]] = []
    passed = True
    cases = build_concurrent_cases()
    for repeat_index in range(args.repeat):
        barrier = threading.Barrier(len(cases))

        def run(case: AccuracyCase) -> dict[str, object]:
            barrier.wait()
            result = request_case(args.url, args.model, case, args.request_timeout)
            result["repeat_index"] = repeat_index
            return result

        with ThreadPoolExecutor(max_workers=len(cases)) as executor:
            results = list(executor.map(run, cases))
        all_results.extend(results)
        for result in results:
            passed = passed and bool(result["passed"])
            status = "PASS" if result["passed"] else "FAIL"
            print(
                f"[{status}] repeat={repeat_index} name={result['name']} "
                f"pt={result['prompt_tokens']} ct={result['completion_tokens']} "
                f"lat={result['latency_s']}s answer={result['content']!r}"
            )

    report = {
        "model": args.model,
        "url": args.url,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "repeat": args.repeat,
        "concurrency": len(cases),
        "passed": passed,
        "results": all_results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
