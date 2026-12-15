# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License").
"""Run a grouped GTest target or suite, retaining per-case XML for every CTest attempt."""

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.logger import logger


def _is_disabled_case(case: ET.Element) -> bool:
    if case.get("status") != "notrun":
        return False
    return (
        case.get("result") == "suppressed"
        or (case.get("name") or "").startswith("DISABLED_")
        or (case.get("classname") or "").startswith("DISABLED_")
    )


def _classify_result(
    return_code: int,
    xml_path: Path,
    suite: str | None = None,
) -> tuple[int, dict[str, int]]:
    counts = {"tests": 0, "disabled": 0, "failed": 0, "skipped": 0}
    try:
        root = ET.parse(xml_path).getroot()
    except (OSError, ET.ParseError):
        logger.exception("Missing or invalid GTest XML: %s", xml_path)
        return 1, counts
    cases = root.findall(".//testcase")
    disabled_cases = [case for case in cases if _is_disabled_case(case)]
    active_cases = [case for case in cases if not _is_disabled_case(case)]
    counts["tests"] = len(active_cases)
    counts["disabled"] = len(disabled_cases)
    counts["failed"] = sum(bool(case.findall("failure") or case.findall("error")) for case in cases)
    counts["skipped"] = sum(case.find("skipped") is not None for case in active_cases)
    if (
        return_code != 0
        or not active_cases
        or counts["failed"]
        or int(root.get("failures", "0"))
        or int(root.get("errors", "0"))
    ):
        return 1, counts
    if root.tag != "testsuites" or int(root.get("tests", "-1")) != len(cases):
        return 1, counts
    if int(root.get("disabled", "0")) != len(disabled_cases):
        return 1, counts
    if any(case.get("status") != "run" for case in active_cases):
        return 1, counts
    if suite is not None and any(case.get("classname") != suite for case in active_cases):
        return 1, counts
    return (77 if counts["skipped"] == len(active_cases) else 0), counts


def _run_grouped(
    binary: str,
    label: str,
    output_root: Path,
    extra_args: list[str],
    *,
    suite: str | None = None,
    exclude_filter: str | None = None,
) -> int:
    output_root.mkdir(parents=True, exist_ok=True)
    safe_prefix = label.replace("/", "_")
    attempt = Path(tempfile.mkdtemp(prefix=f"{safe_prefix}-", dir=output_root))
    xml_path = attempt / "results.xml"
    command = [binary]
    if suite is not None:
        command.append(f"--gtest_filter={suite}.*")
    elif exclude_filter:
        command.append(f"--gtest_filter=-{exclude_filter.lstrip('-')}")
    command.extend([f"--gtest_output=xml:{xml_path}", *extra_args])
    logger.info("Grouped GTest results: %s", attempt)
    started = time.monotonic()
    process = subprocess.Popen(command, start_new_session=True)

    def _forward_signal(signum: int, _frame: object) -> None:
        if process.poll() is None:
            os.killpg(process.pid, signum)
        raise SystemExit(128 + signum)

    previous = {sig: signal.signal(sig, _forward_signal) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        return_code = process.wait()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    try:
        result, counts = _classify_result(return_code, xml_path, suite)
    except (ValueError, TypeError):
        logger.exception("Invalid GTest counts: %s", xml_path)
        result, counts = 1, {}
    summary: dict[str, object] = {
        "name": label,
        "binary_exit_code": return_code,
        "exit_code": result,
        "wall_seconds": time.monotonic() - started,
        "xml": str(xml_path),
        **counts,
    }
    if suite is not None:
        summary["suite"] = suite
    if exclude_filter:
        summary["exclude"] = exclude_filter
    (attempt / "result.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Grouped GTest %s: %s", label, summary)
    return result


def _run_suite(binary: str, suite: str, output_root: Path, extra_args: list[str]) -> int:
    return _run_grouped(binary, suite, output_root, extra_args, suite=suite)


def _parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--suite")
    parser.add_argument("--name")
    parser.add_argument("--exclude")
    parser.add_argument("--output-root", required=True, type=Path)
    args, extra = parser.parse_known_args(argv)
    if bool(args.suite) == bool(args.name):
        parser.error("pass exactly one of --suite or --name")
    if args.suite and args.exclude:
        parser.error("--exclude cannot be combined with --suite")
    if extra and extra[0] == "--":
        extra = extra[1:]
    return args, extra


def _main() -> int:
    args, extra = _parse_args()
    if args.suite:
        return _run_suite(args.binary, args.suite, args.output_root, extra)
    return _run_grouped(
        args.binary,
        args.name,
        args.output_root,
        extra,
        exclude_filter=args.exclude,
    )


if __name__ == "__main__":
    raise SystemExit(_main())
