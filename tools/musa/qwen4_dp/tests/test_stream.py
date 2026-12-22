#!/usr/bin/env python3
"""Paired Qwen4 remote PD chat regressions. Python 3.9+, standard library only.

    python3 test_stream.py --url http://127.0.0.1:27100/v1/chat/completions
    python3 test_stream.py --url http://127.0.0.1:27100 --run --out ./stream-results

The first command only prints the plan. --out must be a new directory.
Exit 1 means a transport, protocol, content, or stream parity check failed.
"""
import argparse
import base64
import http.client
import json
import struct
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Case:
    name: str
    prompt: str
    expected: str
    image: bool = False
    limit: int = 32
    stop: str = ""
    invalid: bytes = b""


def cases():
    # In the Qwen4 tokenizer the unused stop has five tokens. The matched
    # stop has four tokens and the microscope starts with three byte tokens.
    text = "Reply with exactly the single word Red."
    image = "Give the color in the picture as one word."
    numbers = "Reply with exactly this sequence: 1 2 3 4 5. No punctuation."
    for suffix, stop in [("", ""), ("_hold", " not anywhere in this output")]:
        for budget in (32, 1):
            tag = suffix + ("_one" if budget == 1 else "")
            yield Case("text" + tag, text, "Red", False, budget, stop)
            yield Case("img" + tag, image, "Red", True, budget, stop)
        yield Case("num" + suffix, numbers, "1 2 3 4 5", stop=stop)
        yield Case("utf8" + suffix, "只输出以下原文，不要加引号、空格或解释：🔬科学", "🔬科学", stop=stop)
    yield Case("num_matched", numbers, "1 2", stop=" 3 4")
    for name, data in [
        ("high_surrogate", rb"\uD83D"),
        ("low_surrogate", rb"\uDC00"),
        ("bad_utf8", b"bad\xbf"),
    ]:
        yield Case(name, "INVALID_MARKER", "", invalid=data)


def red_patch():
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    scanline = b"\0" + bytes([245, 0, 0]) * 256
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(scanline * 256))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def payload(case, model, stream):
    content = case.prompt
    if case.image:
        content = [
            {"type": "image_url", "image_url": {"url": red_patch()}},
            {"type": "text", "text": case.prompt},
        ]
    body = dict(
        model=model,
        stream=stream,
        max_tokens=case.limit,
        temperature=0,
        chat_template_kwargs={"enable_thinking": False},
        messages=[{"role": "user", "content": content}],
    )
    if stream:
        body["stream_options"] = {"include_usage": True}
    if case.stop:
        body["stop"] = [case.stop]
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    # Insert actual invalid wire data, not a doubly escaped valid text string.
    if case.invalid:
        raw = raw.replace(
            b'"content": "INVALID_MARKER"', b'"content": "' + case.invalid + b'"'
        )
    return raw


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sse(text):
    events = []
    done = False
    for line in text.split("\n"):
        line = line.rstrip("\r")
        if not line or line.startswith(":"):
            continue
        check(not done, "extra data after [DONE]")
        check(line.startswith("data:"), "unexpected SSE line")
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
        else:
            events.append(json.loads(data))
    check(done, "missing [DONE]")
    return events


def validate(case, stream, status, mime, raw):
    check(raw, f"empty HTTP {status} response")
    text = raw.decode("utf-8", errors="strict")
    if case.invalid or status != 200:
        check(
            mime == "application/json", f"HTTP {status} has invalid error MIME {mime!r}"
        )
        error = json.loads(text).get("error")
        check(
            isinstance(error, dict)
            and isinstance(error.get("message"), str)
            and error["message"].strip(),
            f"HTTP {status} without structured error",
        )
        check(case.invalid and status == 400, f"unexpected HTTP {status} {error!r}")
        check(
            error.get("type") == "invalid_request_error"
            and error.get("code") == "invalid_request",
            f"wrong error {error!r}",
        )
        return {"error_type": error["type"], "error_code": error["code"]}

    expected_mime = "text/event-stream" if stream else "application/json"
    check(mime == expected_mime, f"unexpected MIME {mime!r}")
    events = sse(text) if stream else [json.loads(text)]
    chunks, reasons, ids, roles, usages = [], [], set(), [], []
    for event in events:
        check("error" not in event, f"error inside HTTP 200: {event.get('error')!r}")
        expected_object = "chat.completion.chunk" if stream else "chat.completion"
        check(event.get("object") == expected_object, "bad response object")
        check(isinstance(event.get("id"), str) and event["id"], "missing response id")
        ids.add(event["id"])
        if event.get("usage") is not None:
            usages.append(event["usage"])
        choices = event["choices"]
        if stream and choices == [] and event.get("usage") is not None:
            continue
        check(len(choices) == 1 and choices[0]["index"] == 0, "expected one choice")
        choice = choices[0]
        check(not reasons, "choice after finish")
        message = choice["delta" if stream else "message"]
        if "role" in message:
            roles.append(message["role"])
        check(
            not message.get("tool_calls") and not message.get("reasoning_content"),
            "unexpected tool or reasoning output",
        )
        fragment = message.get("content")
        if fragment is not None:
            check(isinstance(fragment, str), "non-text content")
            fragment.encode(
                "utf-8", errors="strict"
            )  # Reject escaped unpaired surrogates.
            check("\ufffd" not in fragment, "replacement character in output")
            chunks.append(fragment)
        if choice.get("finish_reason"):
            reasons.append(choice["finish_reason"])
    check(len(ids) == 1 and roles == ["assistant"], "missing or inconsistent id/role")
    check(reasons == ["length" if case.limit == 1 else "stop"], f"finish {reasons!r}")
    check(len(usages) == 1, "expected exactly one usage record")
    usage = usages[0]
    prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
    check(
        type(prompt) is int
        and prompt > 0
        and type(completion) is int
        and 0 < completion <= case.limit
        and usage["total_tokens"] == prompt + completion,
        f"bad token accounting {usage!r}",
    )
    content = "".join(chunks)
    if case.expected == "Red":
        correct = content.strip().casefold() == "red"
    else:
        correct = content == case.expected
    check(correct, f"expected {case.expected!r}, got {content!r}")
    # Keep the exact unmodified text, including leading spaces, for parity checks.
    return dict(
        content=content,
        finish_reason=reasons[0],
        prompt_tokens=prompt,
        completion_tokens=completion,
    )


def post(endpoint, body, timeout):
    connection = (
        http.client.HTTPSConnection
        if endpoint.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = connection(endpoint.hostname, endpoint.port, timeout=timeout)
    try:
        conn.request("POST", endpoint.path, body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        return (
            response.status,
            response.headers.get_content_type(),
            response.getheader("x-request-id"),
            response.read(),
        )
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--url", required=True, help="Server base URL or full chat completions URL"
    )
    parser.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    parser.add_argument(
        "--timeout", type=float, default=45, help="socket timeout in seconds"
    )
    parser.add_argument("--out", type=Path, help="save raw replies and report.json")
    parser.add_argument("--run", action="store_true", help="actually send requests")
    args = parser.parse_args()
    target = urlsplit(args.url)
    if (
        target.scheme not in ("http", "https")
        or not target.hostname
        or target.username
        or target.query
        or target.fragment
        or args.timeout <= 0
    ):
        parser.error(
            "expected an HTTP(S) URL without credentials, query, or fragment and a positive timeout"
        )
    path = target.path.rstrip("/")
    if path in ("", "/v1"):
        path = "/v1/chat/completions"
    if not path.endswith("/v1/chat/completions"):
        parser.error("--url should end in /v1/chat/completions")
    target = target._replace(path=path)

    plan = list(cases())
    print(
        f"{len(plan)} pairs, {2 * len(plan)} requests, {args.model}, {target.geturl()}"
    )
    if not args.run:
        print("DRY RUN. No requests sent. Add --run to execute.")
        for c in plan:
            print(
                c.name,
                "HTTP 400"
                if c.invalid
                else f"max_tokens={c.limit}, stop={c.stop!r}, expected={c.expected!r}",
            )
        return 0
    if args.out:
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    for case in plan:
        row = {"case": case.name, "errors": []}
        for stream in (False, True):
            label = "stream" if stream else "nonstream"
            result = row[label] = {}
            try:
                status, mime, xid, raw = post(
                    target, payload(case, args.model, stream), args.timeout
                )
                result.update(http=status, mime=mime, x_request_id=xid, size=len(raw))
                if args.out:
                    (args.out / f"{case.name}_{label}.txt").write_bytes(raw)
                result["answer"] = validate(case, stream, status, mime, raw)
            except (
                OSError,
                http.client.HTTPException,
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                AttributeError,
            ) as exc:
                row["errors"].append(f"{label}: {exc}")
        if not row["errors"] and row["nonstream"]["answer"] != row["stream"]["answer"]:
            row["errors"].append(
                "stream/nonstream mismatch (including whitespace or usage)"
            )
        row["ok"] = not row["errors"]
        print(
            "PASS" if row["ok"] else "FAIL",
            case.name,
            repr(row["nonstream"].get("answer")),
            repr(row["stream"].get("answer")),
            *row["errors"],
            flush=True,
        )
        rows.append(row)
    failed = sum(not r["ok"] for r in rows)
    report = dict(
        url=target.geturl(),
        model=args.model,
        pairs=len(rows),
        failed=failed,
        results=rows,
    )
    if args.out:
        (args.out / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(f"{len(rows) - failed}/{len(rows)} pairs passed")
    return int(failed != 0)


if __name__ == "__main__":
    sys.exit(main())
