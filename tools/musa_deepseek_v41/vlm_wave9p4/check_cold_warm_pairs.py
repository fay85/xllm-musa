#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0
"""Compare consecutive greedy responses without the kit's per-row warmup."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
from typing import Any
from urllib.request import Request, urlopen


def send(url: str, body: bytes) -> dict[str, Any]:
    request = Request(url, body, {"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        data = json.load(response)
    (choice,) = data["choices"]
    usage = data["usage"]
    message = choice["message"]
    if not any(message.get(k) for k in ("content", "reasoning_content", "tool_calls")):
        raise ValueError("empty completion")
    if not choice.get("finish_reason") or usage["completion_tokens"] <= 0:
        raise ValueError("incomplete response")
    signature = [message, choice["finish_reason"], usage["completion_tokens"]]
    return {
        "id": data.get("id"),
        "cached": usage.get("prompt_tokens_details", {}).get("cached_tokens"),
        "length": usage["completion_tokens"],
        "digest": hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True, help="Trusted local reproduction kit")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--url", required=True, help="Full chat/completions endpoint")
    parser.add_argument("--out", type=Path, required=True, help="New JSONL result file")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--rows", type=int, default=8)
    subset.add_argument("--row-ids", nargs="+", help="Replay these row IDs in the given order")
    parser.add_argument("--model", default="DeepSeek-V4.1-Flash-1017-W4AFP8-mt")
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")
    if not (args.kit / "replay_full.py").is_file():
        parser.error("replay_full.py not found in --kit")
    sys.path.insert(0, str(args.kit.resolve()))
    replay = importlib.import_module("replay_full")
    rows, payload, manifest = replay.load_workload(args.bundle, "real", args.model)
    if args.row_ids:
        by_id = {r["row_id"]: r for r in rows}
        try:
            plan = [by_id[key] for key in args.row_ids]
        except KeyError as exc:
            parser.error(f"unknown row ID: {exc.args[0]}")
    else:
        workers = {r["worker"] for r in manifest["workers"][:4]}
        plan = [r for r in rows if r["worker"] in workers][:args.rows]
        if len(plan) != args.rows:
            parser.error("not enough rows in the first four workers")
    failed = []
    with args.out.open("x", encoding="utf-8") as result:
        for row in plan:
            body = json.loads(payload(row))
            body.update(stream=False, skip_special_tokens=False, ignore_eos=False)
            if body.get("temperature") != 0:
                parser.error("expected a greedy temperature=0 workload")
            for name in ("stream_options", "logprobs", "top_logprobs"):
                body.pop(name, None)
            wire = json.dumps(body).encode()
            item = {"row_id": row["row_id"], "sha256": hashlib.sha256(wire).hexdigest()}
            try:
                a = send(args.url, wire)
                b = send(args.url, wire)
                item.update(samples=[a, b], ok=a["digest"] == b["digest"])
            except (OSError, KeyError, ValueError, TypeError) as exc:
                item.update(ok=False, error=str(exc))
            if not item["ok"]:
                failed.append(row["row_id"])
            result.write(json.dumps(item) + "\n")
            result.flush()
    print(json.dumps({"rows": len(plan), "matched": len(plan) - len(failed), "failed": failed}))
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
