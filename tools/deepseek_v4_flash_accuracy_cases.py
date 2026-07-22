#!/usr/bin/env python3
"""Accuracy smoke cases for DeepSeek-V4-Flash xLLM serving."""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclasses.dataclass(frozen=True)
class AccuracyCase:
    name: str
    prompt: str
    max_tokens: int
    expected_all: tuple[str, ...]
    canonical: str
    description: str
    suite: str = "smoke"
    validator: str = "contains"


def normalize_text(text: str) -> str:
    text = text.replace("｜", "|").replace("：", ":")
    text = text.replace("，", ",").replace("。", ".")
    return re.sub(r"\s+", "", text)


def long_retrieval_prompt() -> str:
    filler = [
        f"段落{i}: 普通背景信息，与答案无关。请忽略本段内容。"
        for i in range(1, 211)
    ]
    needle = "重要信息：本次检索测试的唯一暗号数字是 7429。"
    content = "\n".join(filler[:150] + [needle] + filler[150:])
    return content + "\n\n问题：上文中明确给出的唯一暗号数字是什么？只回答数字。"


def long_decode_prompt() -> str:
    filler = [
        f"段落{i}: 普通背景信息，与当前输出任务无关。请忽略本段内容。"
        for i in range(1, 211)
    ]
    return "\n".join(filler) + (
        "\n\n请严格只输出从1到64的连续正整数，使用空格分隔，"
        "不要添加解释、标点或其他内容。"
    )


def multi_fact_prompt() -> str:
    return "\n".join(
        [
            "以下是一个小型事实表：",
            "项目代号：海松",
            "负责人：Kim",
            "目标硬件：MUSA S5000",
            "模型名称：DeepSeek-V4-Flash",
            "验证编号：3142",
            "",
            "问题：请按 项目代号|负责人|验证编号 的格式回答，只输出答案。",
        ]
    )


def multi_fact_short_prompt() -> str:
    return "\n".join(
        [
            "Fact table:",
            "Alice code: B22",
            "Kim code: 3142",
            "Bob code: C19",
            "",
            "Question: What is Kim's code? Reply only the code.",
        ]
    )


def build_cases() -> list[AccuracyCase]:
    return [
        AccuracyCase(
            name="short_qa_beijing",
            prompt="北京是中国的什么城市？只回答两个字。",
            max_tokens=2,
            expected_all=("首都",),
            canonical="首都",
            description="short Chinese QA",
        ),
        AccuracyCase(
            name="simple_math_result_extract",
            prompt="等式：9 + 8 = 17。请只输出等号右侧的结果数字。",
            max_tokens=2,
            expected_all=("17",),
            canonical="17",
            description="simple arithmetic result extraction",
        ),
        AccuracyCase(
            name="simple_math_one_token_debug",
            prompt="等式：9 + 8 = 17。请只输出等号右侧的结果数字。",
            max_tokens=1,
            expected_all=("17",),
            canonical="17",
            description="simple arithmetic one-token debug",
        ),
        AccuracyCase(
            name="multi_fact_short_retrieval",
            prompt=multi_fact_short_prompt(),
            max_tokens=3,
            expected_all=("3142",),
            canonical="3142",
            description="short multi-fact retrieval",
            suite="extended",
        ),
        AccuracyCase(
            name="multi_fact_formatting_extended",
            prompt=multi_fact_prompt(),
            max_tokens=32,
            expected_all=("海松", "Kim", "3142"),
            canonical="海松|Kim|3142",
            description="extended multi-fact retrieval and formatting",
            suite="extended",
        ),
        AccuracyCase(
            name="long_context_retrieval_7429",
            prompt=long_retrieval_prompt(),
            max_tokens=12,
            expected_all=("7429",),
            canonical="7429",
            description="long-context needle retrieval",
            suite="extended",
        ),
        AccuracyCase(
            name="long_decode_count_1_to_128",
            prompt=(
                "请严格只输出从1到128的连续正整数，使用空格分隔，"
                "不要添加解释、标点或其他内容。"
            ),
            max_tokens=256,
            expected_all=("1", "128"),
            canonical="1..128",
            description="256-token ordered decode",
            suite="long_decode",
            validator="count_1_to_128",
        ),
        AccuracyCase(
            name="long_context_decode_count_1_to_64",
            prompt=long_decode_prompt(),
            max_tokens=128,
            expected_all=("1", "64"),
            canonical="1..64",
            description="long-context 128-token ordered decode",
            suite="long_decode",
            validator="count_1_to_64",
        ),
    ]


def canonicalize(case: AccuracyCase, content: str) -> str:
    normalized = normalize_text(content)
    expected_normalized = tuple(normalize_text(item) for item in case.expected_all)
    if all(item in normalized for item in expected_normalized):
        return case.canonical
    return normalized


def pass_expected(case: AccuracyCase, content: str) -> bool:
    if case.validator.startswith("count_1_to_"):
        upper_bound = int(case.validator.removeprefix("count_1_to_"))
        numbers = [int(value) for value in re.findall(r"\d+", content)]
        return numbers == list(range(1, upper_bound + 1))
    normalized = normalize_text(content)
    return all(normalize_text(item) in normalized for item in case.expected_all)


def extract_content(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    first = choices[0] or {}
    message = first.get("message")
    if isinstance(message, dict):
        return str(message.get("content") or "")
    return str(first.get("text") or "")


def request_case(url: str, model: str, case: AccuracyCase, timeout: float) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": case.prompt}],
        "max_tokens": case.max_tokens,
        "temperature": 0,
    }
    # Keep the HTTP request body ASCII-only. Some C++/brpc JSON paths handle
    # escaped Unicode more reliably than raw UTF-8 request payloads.
    body = json.dumps(payload).encode("utf-8")
    started = time.perf_counter()
    result: dict[str, Any] = {
        "name": case.name,
        "description": case.description,
        "expected_all": list(case.expected_all),
        "expected_canonical": case.canonical,
        "ok_http": False,
        "passed": False,
        "canonical": "",
        "content": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "finish_reason": "",
        "latency_s": 0.0,
        "error": "",
    }
    try:
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        data = json.loads(raw)
        usage = data.get("usage") or {}
        choices = data.get("choices") or [{}]
        content = extract_content(data)
        result.update(
            {
                "ok_http": True,
                "passed": pass_expected(case, content),
                "canonical": canonicalize(case, content),
                "content": content,
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                "finish_reason": str((choices[0] or {}).get("finish_reason") or ""),
            }
        )
    except urllib.error.HTTPError as exc:
        body_text = exc.read().decode("utf-8", errors="replace")
        result["error"] = f"HTTP {exc.code}: {body_text[:500]}"
    except Exception as exc:  # noqa: BLE001 - smoke script should record all failures.
        result["error"] = repr(exc)
    finally:
        result["latency_s"] = round(time.perf_counter() - started, 3)
    return result


def run_cases(args: argparse.Namespace) -> int:
    if args.repeat <= 0:
        print("--repeat must be positive", file=sys.stderr)
        return 2
    cases = build_cases()
    selected = set(args.case or [])
    if selected:
        cases = [case for case in cases if case.name in selected]
        missing = selected.difference(case.name for case in cases)
        if missing:
            print(f"Unknown case(s): {', '.join(sorted(missing))}", file=sys.stderr)
            return 2
    elif args.suite != "all":
        cases = [case for case in cases if case.suite == args.suite]

    print(
        f"# DeepSeek-V4-Flash accuracy smoke: model={args.model} url={args.url}",
        flush=True,
    )
    results = []
    timed_out = False
    for case in cases:
        for repeat_index in range(args.repeat):
            result = request_case(args.url, args.model, case, args.request_timeout)
            result["repeat_index"] = repeat_index
            results.append(result)
            status = "PASS" if result["passed"] else "FAIL"
            repeat_label = (
                f" repeat={repeat_index + 1}/{args.repeat}"
                if args.repeat > 1
                else ""
            )
            print(
                f"[{status}] {case.name}{repeat_label} "
                f"pt={result['prompt_tokens']} "
                f"ct={result['completion_tokens']} "
                f"lat={result['latency_s']:.1f}s "
                f"canonical={result['canonical']!r}",
                flush=True,
            )
            if result["error"]:
                print(f"        error: {result['error']}", flush=True)
            else:
                snippet = normalize_text(result["content"])[:120]
                print(f"        answer: {snippet}", flush=True)
            if "TimeoutError" in result["error"]:
                print(
                    "# stopping after timeout to avoid concurrent-limit follow-up errors",
                    flush=True,
                )
                timed_out = True
                break
        if timed_out:
            break

    report = {
        "model": args.model,
        "url": args.url,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "repeat": args.repeat,
        "passed": all(item["passed"] for item in results),
        "cases": results,
    }

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"# wrote {output}", flush=True)

    print(f"ACCURACY_CASES: {'PASS' if report['passed'] else 'FAIL'}", flush=True)
    return 0 if report["passed"] else 1


def merge_reports(args: argparse.Namespace) -> int:
    cases: list[dict[str, Any]] = []
    model = ""
    url = ""
    for report_path in args.reports:
        report = json.loads(Path(report_path).read_text())
        if not model:
            model = str(report.get("model") or "")
        if not url:
            url = str(report.get("url") or "")
        cases.extend(report.get("cases") or [])

    merged = {
        "model": model,
        "url": url,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "passed": bool(cases) and all(bool(case.get("passed")) for case in cases),
        "cases": cases,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n")
    print(f"# merged {len(args.reports)} reports into {output}", flush=True)
    print(f"ACCURACY_CASES_MERGED: {'PASS' if merged['passed'] else 'FAIL'}", flush=True)
    return 0 if merged["passed"] else 1


def compare_reports(args: argparse.Namespace) -> int:
    left = json.loads(Path(args.left).read_text())
    right = json.loads(Path(args.right).read_text())
    left_cases = {item["name"]: item for item in left.get("cases", [])}
    right_cases = {item["name"]: item for item in right.get("cases", [])}
    names = sorted(set(left_cases) | set(right_cases))

    print("# fused vs fallback comparison")
    passed = True
    for name in names:
        lcase = left_cases.get(name)
        rcase = right_cases.get(name)
        if lcase is None or rcase is None:
            print(f"[FAIL] {name}: missing in one report")
            passed = False
            continue
        same = lcase.get("canonical") == rcase.get("canonical")
        ok = bool(lcase.get("passed")) and bool(rcase.get("passed")) and same
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {name}: fused={lcase.get('canonical')!r} "
            f"fallback={rcase.get('canonical')!r}"
        )
        if not ok:
            passed = False

    print(f"FUSED_FALLBACK_COMPARE: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


def list_cases(_: argparse.Namespace) -> int:
    for case in build_cases():
        print(
            f"{case.name}\t{case.suite}\t{case.description}"
            f"\texpects={','.join(case.expected_all)}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run fixed accuracy cases against one server")
    run.add_argument("--url", required=True)
    run.add_argument("--model", default="DeepSeek-V4-Flash")
    run.add_argument("--output")
    run.add_argument("--request-timeout", type=float, default=300.0)
    run.add_argument("--repeat", type=int, default=1)
    run.add_argument(
        "--suite",
        choices=("smoke", "extended", "long_decode", "all"),
        default="smoke",
        help="case suite to run when --case is not set",
    )
    run.add_argument("--case", action="append", help="run only a named case")
    run.set_defaults(func=run_cases)

    compare = sub.add_parser("compare", help="compare two run reports")
    compare.add_argument("left")
    compare.add_argument("right")
    compare.set_defaults(func=compare_reports)

    merge = sub.add_parser("merge", help="merge per-case run reports")
    merge.add_argument("--output", required=True)
    merge.add_argument("reports", nargs="+")
    merge.set_defaults(func=merge_reports)

    cases = sub.add_parser("list", help="list fixed cases")
    cases.set_defaults(func=list_cases)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
