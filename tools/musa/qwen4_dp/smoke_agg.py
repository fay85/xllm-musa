#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check each native replica with two long-text prompts and one local PNG."""

import argparse
import base64
import io
import json
import os
from pathlib import Path
import re
import secrets
import time
from typing import Any
import urllib.request
import urllib.error

from PIL import Image


def _inputs(model: str, tag: str) -> list[tuple[str, dict[str, Any]]]:
    common = {"model": model, "temperature": 0, "max_tokens": 24,
              "chat_template_kwargs": {"enable_thinking": False}}
    prefix = "Record " + tag + "\n" + "The archive records a stable measurement for the long prefix cache path. " * 2170
    rows = []
    for key, stream in [("BLUE", False), ("GREEN", True)]:
        text = prefix + "\nReply with exactly this single word, in uppercase: " + key
        payload = dict(common, messages=[{"role": "user", "content": text}], stream=stream)
        if stream:
            payload["stream_options"] = {"include_usage": True}
        rows.append((key, payload))
    data = io.BytesIO()
    Image.new("RGB", (256, 256), color=(251, 0, 0)).save(data, format="PNG")
    image_url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
    parts = [{"type": "image_url", "image_url": {"url": image_url}},
             {"type": "text", "text": "Name the image color in one uppercase English word."}]
    rows.append(("RED", dict(common, messages=[{"role": "user", "content": parts}], stream=False)))
    return rows


def _parse(raw: bytes, stream: bool) -> dict[str, Any]:
    events = []
    if stream:
        lines = [s[5:].strip() for s in raw.splitlines() if s.startswith(b"data:")]
        if not lines or lines[-1] != b"[DONE]":
            raise ValueError("Missing SSE terminal marker")
        events = [json.loads(s) for s in lines[:-1] if s]
    else:
        events.append(json.loads(raw))
    ids = {e["id"] for e in events if e.get("id")}
    if len(ids) != 1:
        raise ValueError("Missing or inconsistent response id")
    choices = [c for e in events for c in e.get("choices", [])]
    if not any(c.get("finish_reason") for c in choices):
        raise ValueError("Missing finish reason")
    messages = [c.get("delta" if stream else "message") or {} for c in choices]
    usage = next((e["usage"] for e in reversed(events) if e.get("usage")), {})
    return dict(request_id=ids.pop(), content="".join(m.get("content") or "" for m in messages),
                reasoning=any(m.get("reasoning_content") or m.get("reasoning") for m in messages),
                prompt=int(usage.get("prompt_tokens", 0)), output=int(usage.get("completion_tokens", 0)),
                cached=int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)))


def _request(url: str, key: str, payload: dict[str, Any], path: Path) -> dict[str, Any]:
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    start = time.perf_counter()
    result = {"expected": key, "stream": payload["stream"], "errors": []}
    try:
        try:
            response = opener.open(req, timeout=240)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            raw = response.read()
            path.write_bytes(raw)
            result.update(status=response.status, body_bytes=len(raw))
            if response.status != 200 or not raw:
                raise ValueError("Unexpected HTTP status or empty body")
            result.update(_parse(raw, payload["stream"]))
            if result["content"].strip().strip(".!").upper() != key or result["reasoning"]:
                result["errors"].append("wrong_answer_or_reasoning")
            if result["output"] <= 0:
                result["errors"].append("zero_output_tokens")
            if key != "RED" and result["prompt"] < 28000:
                result["errors"].append("short_prompt")
            if key == "GREEN" and result["cached"] < 20000:
                result["errors"].append("missing_warm_hit")
    except (OSError, TypeError, KeyError, ValueError) as error:
        result["errors"].append(repr(error))
    result["elapsed_ms"] = round(1000 * (time.perf_counter() - start), 2)
    return result


def _evidence(log: Path, requests: list[dict[str, Any]]) -> dict[str, Any]:
    ids = {r["request_id"] for r in requests if "request_id" in r}
    lines = log.read_text(errors="replace").splitlines()
    startup = next((line for line in lines if "Master init options:" in line), "")
    options = dict(re.findall(r"(\w+): ([^,\]]+)", startup.split("Options: [")[-1]))
    expected = dict(instance_role="DEFAULT", enable_disagg_pd="0", enable_service_routing="0",
                    enable_prefix_cache="1", backend="vlm", num_speculative_tokens="2",
                    speculative_algorithm="MTP", enable_prefill_piecewise_graph="1", nnodes="1")
    stats = [l for l in lines if "request.cpp:" in l and any(f"request_id: {i}," in l for i in ids)]
    proposed = sum(int(v) for l in stats for v in re.findall(r"speculative_proposed_tokens: (\d+)", l))
    accepted = sum(int(v) for l in stats for v in re.findall(r"speculative_accepted_tokens: (\d+)", l))
    pd = sum("[PDTransfer]" in l for l in lines)
    mismatch = [k for k, v in expected.items() if options.get(k) != v]
    errors = []
    if mismatch:
        errors.append("incorrect_runtime_options")
    if pd:
        errors.append("PD_transfer_seen")
    if len(stats) != len(requests):
        errors.append("missing_per_request_log")
    if proposed <= 0:
        errors.append("missing_MTP_proposals")
    return dict(log=str(log), option_mismatch=mismatch, options=options, stats=stats,
                mtp_proposed=proposed, mtp_accepted=accepted, pd_transfers=pd,
                piecewise_replay_seen=any("QWEN4_PIECEWISE_REPLAY" in l for l in lines),
                errors=errors)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--wait", type=float, default=1200)
    args = parser.parse_args()
    os.umask(0o077)
    run = args.run_dir.resolve()
    deadline = time.monotonic() + args.wait
    while not (run / "READY").is_file():
        if time.monotonic() > deadline:
            parser.error(f"No READY in {run}")
        time.sleep(2)
    profile = json.loads((run / "profile.json").read_text())
    out = args.out or run / ("smoke-" + secrets.token_hex(4))
    out.mkdir(parents=True, exist_ok=False)
    inputs = _inputs(profile["model"], secrets.token_hex(8))
    results = []
    for engine in profile["engines"]:
        name = engine["name"]
        rows = []
        for key, payload in inputs:
            row = _request(engine["url"], key, payload, out / f"{name}_{key}.response")
            rows.append(row)
            print(json.dumps({"worker": name, **row}), flush=True)
            time.sleep(0.35)
        evidence = _evidence(run / "logs" / (name + ".log"), rows)
        ok = not evidence["errors"] and all(not r["errors"] for r in rows)
        results.append(dict(worker=name, gpu=engine["gpu"], url=engine["url"], requests=rows,
                            evidence=evidence, passed=ok))
        (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(dict(summary=str(out / "summary.json"), passed=sum(r["passed"] for r in results),
                          total=len(results))))
    return int(not results or not all(r["passed"] for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
