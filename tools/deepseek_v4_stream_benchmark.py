#!/usr/bin/env python3
"""Measure one DeepSeek-V4 streaming request with deterministic token lengths."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any


CONTEXT = (
    "Transformer inference has a prefill phase and a decode phase. "
    "The prefill phase processes all prompt tokens, while decode appends one "
    "token at a time and reuses paged key-value cache entries. Sparse attention "
    "uses an indexer to select compressed history and combines it with a recent "
    "sliding window. Expert-parallel mixture-of-experts layers route each token "
    "to selected experts and use collective communication to combine results. "
)


def _chat_token_ids(tokenizer: Any, prompt: str) -> list[int]:
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
    bos = tokenizer.bos_token or "<\uff5cbegin\u2581of\u2581sentence\uff5c>"
    rendered = (
        bos
        + "<\uff5cUser\uff5c>"
        + prompt
        + "<\uff5cAssistant\uff5c></think>"
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def _build_prompt(tokenizer: Any, input_tokens: int, count_to: int) -> tuple[str, int]:
    instruction = (
        f"\n\nIgnore the background text. Output only the consecutive integers "
        f"from 1 through {count_to}, separated by one ASCII space. Do not add "
        "explanations or punctuation."
    )
    context_ids = tokenizer.encode(CONTEXT, add_special_tokens=False)
    body_ids: list[int] = []
    while len(_chat_token_ids(tokenizer, tokenizer.decode(body_ids) + instruction)) < input_tokens:
        body_ids.extend(context_ids)

    while body_ids:
        prompt = tokenizer.decode(body_ids, skip_special_tokens=True) + instruction
        token_count = len(_chat_token_ids(tokenizer, prompt))
        if token_count <= input_tokens:
            break
        body_ids.pop()

    prompt = tokenizer.decode(body_ids, skip_special_tokens=True) + instruction
    token_count = len(_chat_token_ids(tokenizer, prompt))
    if abs(token_count - input_tokens) > 2:
        raise RuntimeError(
            "could not build prompt within two tokens of the target: "
            f"target={input_tokens}, actual={token_count}"
        )
    return prompt, token_count


def _parse_stream(
    url: str,
    model: str,
    prompt: str,
    output_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": output_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    started = time.perf_counter()
    first_content_at: float | None = None
    last_content_at: float | None = None
    content_parts: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    chunk_count = 0

    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0] or {}
            if choice.get("finish_reason") is not None:
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}
            text = delta.get("content")
            if text is None:
                text = choice.get("text")
            if not text:
                continue
            now = time.perf_counter()
            if first_content_at is None:
                first_content_at = now
            last_content_at = now
            content_parts.append(str(text))
            chunk_count += 1

    ended = time.perf_counter()
    if first_content_at is None:
        raise RuntimeError("stream completed without a content token")

    completion_tokens = int(usage.get("completion_tokens") or 0)
    if completion_tokens > 0:
        completion_tokens_source = "usage"
    elif finish_reason == "length":
        # xLLM may omit usage in streaming responses, while the service log
        # still reports the requested max_tokens as generated_tokens.
        completion_tokens = output_tokens
        completion_tokens_source = "requested_max_tokens_on_length"
    else:
        completion_tokens = chunk_count
        completion_tokens_source = "nonempty_sse_chunks"
    ttft_ms = (first_content_at - started) * 1000.0
    e2e_ms = (ended - started) * 1000.0
    tpot_ms = (
        (ended - first_content_at) * 1000.0 / (completion_tokens - 1)
        if completion_tokens > 1
        else 0.0
    )
    return {
        "usage": usage,
        "completion_tokens": completion_tokens,
        "completion_tokens_source": completion_tokens_source,
        "stream_content_chunks": chunk_count,
        "finish_reason": finish_reason,
        "ttft_ms": round(ttft_ms, 3),
        "e2e_ms": round(e2e_ms, 3),
        "tpot_ms": round(tpot_ms, 3),
        "tgs_tokens_per_second": round(1000.0 / tpot_ms, 3) if tpot_ms else 0.0,
        "content": "".join(content_parts),
        "last_content_ms": round((last_content_at - started) * 1000.0, 3)
        if last_content_at is not None
        else None,
    }


def _validate_counting(content: str, count_to: int) -> dict[str, Any]:
    numbers = [int(value) for value in re.findall(r"\d+", content)]
    expected = list(range(1, count_to + 1))
    mismatch_index = next(
        (index for index, pair in enumerate(zip(numbers, expected)) if pair[0] != pair[1]),
        None,
    )
    return {
        "passed": numbers == expected,
        "expected_count": count_to,
        "actual_count": len(numbers),
        "first_numbers": numbers[:10],
        "last_numbers": numbers[-10:],
        "mismatch_index": mismatch_index,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="DeepSeek-V4-Flash")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--input-tokens", type=int, default=3500)
    parser.add_argument("--output-tokens", type=int, default=1500)
    parser.add_argument("--count-to", type=int, default=750)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--output")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True
    )
    prompt, prompt_tokens = _build_prompt(
        tokenizer, args.input_tokens, args.count_to
    )
    result = _parse_stream(
        args.url,
        args.model,
        prompt,
        args.output_tokens,
        args.timeout,
    )
    content = result.pop("content")
    report = {
        "model": args.model,
        "url": args.url,
        "prompt_tokens_built": prompt_tokens,
        "output_tokens_requested": args.output_tokens,
        "count_to": args.count_to,
        "metrics": result,
        "accuracy": _validate_counting(content, args.count_to),
        "content_prefix": content[:256],
        "content_suffix": content[-256:],
    }
    report_text = json.dumps(report, indent=2, ensure_ascii=False)
    print(report_text, flush=True)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(report_text + "\n", encoding="utf-8")
    return 0 if report["accuracy"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
