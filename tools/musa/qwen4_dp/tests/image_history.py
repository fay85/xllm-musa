#!/usr/bin/env python3
"""Isolated Qwen4 tool-history matrix. No requests unless explicitly passed --run.

python3 -B image_history.py --self-test
python3 -B image_history.py --url http://127.0.0.1:27100 --out results --run

The same two calls and reversed tool results are used in every history case.
An answer probe expects Shanghai=26 without calling tools. A fresh-reading probe
expects a single read_station_weather(city=Shanghai) call. No tool is executed.
Optional --controls adds four single-turn calls without any tool history.
"""
import argparse
import collections
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from types import SimpleNamespace
import urllib.error
import urllib.request

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "accept.py"
spec = importlib.util.spec_from_file_location("qwen_accept", SOURCE)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def build(model, controls=False, rounds=1):
    reference = next(
        p
        for p in a.probes(SimpleNamespace(suites=["tools"], tool_rounds=1, model=model), None)
        if p["expected"] == "weather"
    )
    image = a.red_image()
    for rep in range(rounds):
        for scenario in ["answer", "fresh"] + (["control"] if controls else []):
            for with_image in [False, True]:
                for stream in [False, True]:
                    for form in ["none"] if scenario == "control" else ["string", "dict"]:
                        body = copy.deepcopy(reference["body"])
                        if scenario != "control":
                            msgs = a.history(args_dict=form == "dict", reverse=True)
                            if scenario == "fresh":
                                msgs[-1] = a.user(
                                    "Both earlier readings have expired. Get a fresh reading. "
                                    + body["messages"][0]["content"]
                                )
                            body["messages"] = msgs
                        if with_image:
                            last = body["messages"][-1]
                            last["content"] = [
                                {"type": "image_url", "image_url": {"url": image}},
                                {"type": "text", "text": last["content"]},
                            ]
                        body["stream"] = stream
                        if stream:
                            body["stream_options"] = {"include_usage": True}
                        else:
                            body.pop("stream_options", None)
                        media = "image" if with_image else "text"
                        yield dict(
                            name=f"r{rep+1:02}_{scenario}_{media}_{form}_s{int(stream)}",
                            group="tools",
                            round=rep + 1,
                            scenario=scenario,
                            media=media,
                            form=form,
                            expected="history" if scenario == "answer" else "weather",
                            body=body,
                        )


def wire(case):
    return a.dump(case["body"]).encode("utf-8")


def plan(case):
    data = wire(case)
    return dict(
        **{k: v for k, v in case.items() if k != "body"},
        stream=case["body"]["stream"],
        input_sha256=a.sha(data),
        request_bytes=len(data),
    )


def check_matrix(cases):
    by_name = set()
    pairs = {}
    for c in cases:
        b = c["body"]
        msgs = b["messages"]
        assert len(b["tools"]) == 14 and b["temperature"] == 0
        assert b["chat_template_kwargs"] == {"enable_thinking": False}
        assert c["name"] not in by_name
        by_name.add(c["name"])
        assert ("stream_options" in b) == b["stream"]
        assert isinstance(msgs[-1]["content"], list) == (c["media"] == "image")
        if c["scenario"] == "control":
            assert len(msgs) == 1
            continue
        assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "tool", "user"]
        calls = msgs[1]["tool_calls"]
        assert [t["id"] for t in calls] == ["weather_Shanghai", "weather_Tokyo"]
        assert [m["tool_call_id"] for m in msgs[2:4]] == [t["id"] for t in reversed(calls)]
        normalized = copy.deepcopy(b)
        for t in normalized["messages"][1]["tool_calls"]:
            fn = t["function"]
            assert isinstance(fn["arguments"], dict if c["form"] == "dict" else str)
            if c["form"] == "string":
                fn["arguments"] = json.loads(fn["arguments"])
        key = c["round"], c["scenario"], c["media"], b["stream"]
        if key in pairs:
            assert pairs.pop(key) == normalized
        else:
            pairs[key] = normalized
    assert not pairs


class Replay(io.BytesIO):
    def __init__(self, raw, status, headers):
        super().__init__(raw)
        self.status = status
        self.headers = headers


def parse(c, raw, status, headers, out):
    # Reuse accept.py's exact OpenAI assembly/validation. The wire bytes were
    # saved first, even when a malformed SSE event would stop its parser.
    row = plan(c)
    row.update(http=status, body_len=len(raw), mime=headers.get("Content-Type"))
    tmp = out / "raw" / (c["name"] + ".parse")
    try:
        a.consume(Replay(raw, status, headers), row["stream"], time.perf_counter(), row, tmp)
    except Exception as exc:
        row["exception"] = type(exc).__name__
    finally:
        tmp.unlink(missing_ok=True)
    for key in (
        "content_times_ms",
        "ttft_content_ms",
        "second_content_ms",
        "gap12_ms",
        "gaps_3_to_6_ms",
        "tpot_content_ms",
        "steady_ms_per_content_event",
    ):
        row.pop(key, None)  # parsing was offline
    return row


def classify(row):
    errors = a.validate(row)
    if row.get("http") == 200 and not row.get("exception"):
        if row["expected"] == "weather":
            if row.get("content", "").strip():
                errors.append("unexpected_text_with_call")

            def strict_object(pairs):
                if len(dict(pairs)) != len(pairs):
                    raise ValueError("duplicate key")
                return dict(pairs)

            for call in row.get("calls", []):
                try:
                    parsed = json.loads(call["args"], object_pairs_hook=strict_object)
                    if parsed != {"city": "Shanghai"}:
                        raise ValueError
                except (ValueError, TypeError, KeyError):
                    errors.append("invalid_weather_arguments")
        elif row.get("finish_reason") != "stop":
            errors.append("unexpected_history_finish")
        if row["stream"] and row.get("role") != "assistant":
            errors.append("missing_assistant_role")
    row["errors"] = sorted(set(errors))
    row["passed"] = not row["errors"]
    return row


def send(c, args, opener):
    data = wire(c)
    path = args.out / "raw" / c["name"]
    (path.with_suffix(".request.json")).write_bytes(data)
    req = urllib.request.Request(
        args.url,
        data=data,
        headers={"Content-Type": "application/json", "Accept-Encoding": "identity"},
    )
    status = None
    headers = {}
    exc = None
    start = time.perf_counter()
    first_data = None
    resp_file = path.with_suffix(".response")
    with resp_file.open("xb") as fp:
        try:
            try:
                response = opener.open(req, timeout=args.timeout)
            except urllib.error.HTTPError as http:
                response = http
            with response:
                status = response.status
                headers = {
                    k: response.headers.get(k)
                    for k in ("Content-Type", "Content-Length", "x-request-id")
                }
                if status == 200 and c["body"]["stream"]:
                    for line in response:
                        fp.write(line)
                        if first_data is None and line.startswith(b"data:"):
                            first_data = round((time.perf_counter() - start) * 1000, 3)
                else:
                    fp.write(response.read())
        except Exception as e:
            exc = type(e).__name__
    wall = round((time.perf_counter() - start) * 1000, 3)
    raw = resp_file.read_bytes()
    row = parse(c, raw, status, headers, args.out)
    if exc:
        row["exception"] = exc
    row.update(wall_ms=wall, first_sse_frame_ms=first_data, response_sha256=a.sha(raw))
    return classify(row)


def summary(rows, planned):
    result = {
        "planned": planned,
        "sent": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "failed": sum(not r["passed"] for r in rows),
        "errors": dict(collections.Counter(err for r in rows for err in r["errors"])),
        "cases": [],
        "by_media_form": {},
        "paired": [],
    }
    groups = collections.defaultdict(list)
    pairs = collections.defaultdict(dict)
    for r in rows:
        entry = {
            k: r.get(k)
            for k in [
                "name",
                "http",
                "passed",
                "errors",
                "body_len",
                "prompt",
                "completion",
                "finish_reason",
                "done",
                "reasoning_chars",
                "xml_leak",
                "wall_ms",
            ]
        }
        entry.update(call_count=len(r.get("calls", [])), structured_error=bool(r.get("error_json")))
        result["cases"].append(entry)
        groups[r["media"] + "_" + r["form"]].append(r)
        if r["form"] != "none":
            pairs[(r["round"], r["scenario"], r["media"], r["stream"])][r["form"]] = r
    for key, v in groups.items():
        result["by_media_form"][key] = {
            "passed": sum(r["passed"] for r in v),
            "n": len(v),
            "http": dict(collections.Counter(str(r["http"]) for r in v)),
        }
    for (rep, scenario, media, stream), ab in pairs.items():
        if len(ab) != 2:
            continue
        x, y = ab["string"], ab["dict"]
        result["paired"].append(
            dict(
                round=rep,
                scenario=scenario,
                media=media,
                stream=stream,
                both_pass=x["passed"] and y["passed"],
                string_status=x["http"],
                dict_status=y["http"],
                same_prompt_length=(x["prompt"] == y["prompt"])
                if x.get("prompt") and y.get("prompt")
                else None,
                same_content=(x["content"] == y["content"])
                if x["passed"] and y["passed"]
                else None,
            )
        )
    return result


def synthetic(c):
    weather = c["expected"] == "weather"
    choice = {"index": 0, "finish_reason": "tool_calls" if weather else "stop"}
    msg = {"role": "assistant", "content": None if weather else "26"}
    if weather:
        msg["tool_calls"] = [
            dict(
                index=0,
                id="synthetic",
                type="function",
                function={"name": "read_station_weather", "arguments": '{"city":"Shanghai"}'},
            )
        ]
    event = {
        "id": "fake",
        "object": "chat.completion",
        "usage": {"prompt_tokens": 100, "completion_tokens": 10},
    }
    if not c["body"]["stream"]:
        return a.dump(dict(**event, choices=[dict(choice, message=msg)])).encode()
    event["object"] = "chat.completion.chunk"
    events = []
    if weather:
        msg["tool_calls"][0]["function"]["arguments"] = '{"city":'
        events.append(dict(id="fake", choices=[{"index": 0, "delta": msg}]))
        msg = {"tool_calls": [dict(index=0, function={"arguments": '"Shanghai"}'})]}
    events.append(dict(**event, choices=[dict(choice, delta=msg)]))
    return ("".join("data: " + a.dump(ev) + "\n\n" for ev in events) + "data: [DONE]\n\n").encode()


def selftest(cases):
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        root = Path(folder)
        (root / "raw").mkdir()

        def mock(c, raw, status=200):
            return classify(parse(c, raw, status, {}, root))

        passed = [mock(c, synthetic(c)) for c in cases]
        assert all(x["passed"] for x in passed)
        assert all(x["both_pass"] for x in summary(passed, len(cases))["paired"])
        c = next(c for c in cases if c["expected"] == "weather" and c["body"]["stream"])
        assert "missing_DONE" in mock(c, synthetic(c).split(b"data: [DONE]")[0])["errors"]
        assert (
            "invalid_structured_tool_call"
            in mock(c, synthetic(c).replace(b"Shanghai", b"Tokyo"))["errors"]
        )
        assert (
            "error_inside_200"
            in mock(c, b'data: {"error":{"code":"invalid_tool_output"}}\n\n')["errors"]
        )
        assert "http_error" in mock(c, b'{"error":{"code":"invalid_request"}}', 400)["errors"]
        assert "empty_200" in mock(c, b"")["errors"]
        assert "client_or_parse_error" in mock(c, b"data: broken\n")["errors"]
    print(
        f"Offline checks passed for {len(cases)} synthetic responses plus six negative cases. No HTTP requests."
    )


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:27100")
    p.add_argument("--out", type=Path)
    p.add_argument("--model", default=a.DEFAULT_MODEL)
    p.add_argument("--timeout", type=float, default=90)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument(
        "--controls", action="store_true", help="Also test fresh calls without any history"
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--run", action="store_true", help="Execute the test matrix, loopback only")
    g.add_argument(
        "--self-test", action="store_true", help="Offline synthetic stream and non-stream fixtures"
    )
    args = p.parse_args()
    if args.rounds < 1 or args.timeout <= 0:
        p.error("Use a positive timeout and number of rounds")
    if not re.fullmatch(
        r"http://127\.0\.0\.1:[0-9]{1,5}(?:/v1(?:/chat/completions)?)?/?", args.url
    ):
        p.error("Use a local http://127.0.0.1:PORT endpoint")
    args.url = args.url.rstrip("/")
    if args.url.endswith("/v1"):
        args.url += "/chat/completions"
    if not args.url.endswith("/v1/chat/completions"):
        args.url += "/v1/chat/completions"
    cases = list(build(args.model, args.controls, args.rounds))
    check_matrix(cases)
    if args.self_test:
        selftest(cases)
        return 0
    if not args.run:
        print(
            a.dump(
                dict(mode="offline", planned=len(cases), sent=0, cases=[c["name"] for c in cases])
            )
        )
        return 0
    if args.out is None:
        p.error("--run requires --out DIR")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        p.error("Choose a new or empty output directory")
    (args.out / "raw").mkdir()
    a.write(
        args.out / "plan.json",
        dict(
            cases=[plan(c) for c in cases],
            model=args.model,
            accept_sha256=a.digest(SOURCE),
            image_history_sha256=a.digest(Path(__file__)),
            url=args.url,
        ),
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), a.NoRedirect())
    rows = []
    for c in cases:
        row = send(c, args, opener)
        rows.append(row)
        with (args.out / "requests.jsonl").open("a") as f:
            print(a.dump(row), file=f)
        s = summary(rows, len(cases))
        a.write(args.out / "summary.json", s)
        print(a.dump(s["cases"][-1]), flush=True)
    print(a.dump({k: s[k] for k in ("sent", "passed", "failed", "by_media_form", "errors")}))
    return int(bool(s["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
