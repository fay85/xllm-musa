#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Audit unit-test additions in a Git diff against AGENTS.md#test-scope."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

_CPP_TEST_FILE_RE = re.compile(r"^tests/(?:.+/)?(?:.+_tests?|test_.+)\.(?:cpp|cc|cu|mu)$")
_PY_TEST_FILE_RE = re.compile(r"^tests/(?:.+/)?(?:test_.+|.+_test)\.py$")
_CMAKE_FILE_RE = re.compile(r"^tests/(?:.+/)?CMakeLists\.txt$")

_CPP_CASE_RE = re.compile(r"^\s*(?:TEST|TEST_F|TEST_P|TYPED_TEST|TYPED_TEST_P)\s*\(")
_PY_CASE_RE = re.compile(r"^\s*(?:async\s+)?def\s+test_[A-Za-z0-9_]*\s*\(")
_CC_TEST_RE = re.compile(r"^\s*cc_test\s*\(")
_PARAMETRIZE_RE = re.compile(
    r"^\s*(?:@pytest\.mark\.parametrize\s*\(|INSTANTIATE_(?:TYPED_)?TEST_(?:SUITE|CASE)_P\s*\()"
)

_GIT_DIFF_PREFIX = (
    "-c",
    "core.quotepath=false",
    "diff",
    "-M",
    "--no-ext-diff",
    "--src-prefix=a/",
    "--dst-prefix=b/",
)
_DEFAULT_BASE_CANDIDATES = ("upstream/main", "origin/main", "main")


@dataclass
class _Counter:
    added: int = 0
    removed: int = 0

    def record(self, is_add: bool, count: int = 1) -> None:
        if is_add:
            self.added += count
        else:
            self.removed += count

    @property
    def net(self) -> int:
        return max(0, self.added - self.removed)


@dataclass
class _FileMetrics:
    path: str
    lines: _Counter = field(default_factory=_Counter)
    cases: _Counter = field(default_factory=_Counter)
    cc_tests: _Counter = field(default_factory=_Counter)
    parametrize: _Counter = field(default_factory=_Counter)


@dataclass
class _BudgetReport:
    scope: str
    new_test_files: list[str] = field(default_factory=list)
    file_metrics: dict[str, _FileMetrics] = field(default_factory=dict)
    prod_lines: _Counter = field(default_factory=_Counter)

    def total(self, metric_name: str) -> _Counter:
        added = sum(getattr(m, metric_name).added for m in self.file_metrics.values())
        removed = sum(getattr(m, metric_name).removed for m in self.file_metrics.values())
        return _Counter(added=added, removed=removed)


def _run_git(args: Sequence[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        cmd_str = " ".join(args)
        raise RuntimeError(proc.stderr.strip() or f"git {cmd_str} failed")
    return proc.stdout


def _repo_root() -> Path:
    return Path(_run_git(["rev-parse", "--show-toplevel"], Path.cwd()).strip())


def _is_test_source(path: str) -> bool:
    return bool(_CPP_TEST_FILE_RE.match(path) or _PY_TEST_FILE_RE.match(path))


def _find_merge_base(repo_root: Path, head: str) -> tuple[str, str] | None:
    for candidate in _DEFAULT_BASE_CANDIDATES:
        probe = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", candidate],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            mb = _run_git(["merge-base", candidate, head], repo_root).strip()
            if mb:
                return mb, candidate
    return None


def _resolve_diff_args(
    repo_root: Path,
    base: str | None,
    head: str | None,
    staged: bool,
    working_tree: bool,
) -> tuple[list[str], str, bool]:
    if staged:
        return ["--cached"], "staged changes", False
    if working_tree:
        return ["HEAD"], "working tree vs HEAD", True

    if base is not None:
        head_ref = head or "HEAD"
        return [f"{base}...{head_ref}"], f"{base}...{head_ref}", False

    if head is not None:
        found = _find_merge_base(repo_root, head)
        if found is None:
            raise RuntimeError("could not resolve a base branch; pass --base explicitly")
        mb, candidate = found
        return [f"{mb}..{head}"], f"{mb[:8]}..{head} (base {candidate})", False

    found = _find_merge_base(repo_root, "HEAD")
    if found is not None:
        mb, candidate = found
        # Diff merge-base against the working tree so committed branch changes
        # plus staged/unstaged/untracked edits are audited together.
        return [mb], f"{mb[:8]}..working-tree (base {candidate})", True

    return ["HEAD"], "working tree vs HEAD", True


def _record_test_line(metrics: _FileMetrics, path: str, body: str, is_add: bool) -> None:
    if _CMAKE_FILE_RE.match(path):
        if _CC_TEST_RE.match(body):
            metrics.cc_tests.record(is_add)
        return

    if _CPP_TEST_FILE_RE.match(path):
        if _CPP_CASE_RE.match(body):
            metrics.cases.record(is_add)
        if _PARAMETRIZE_RE.match(body):
            metrics.parametrize.record(is_add)
    elif _PY_TEST_FILE_RE.match(path):
        if _PY_CASE_RE.match(body):
            metrics.cases.record(is_add)
        if _PARAMETRIZE_RE.match(body):
            metrics.parametrize.record(is_add)


def _parse_name_status_z(output: str) -> list[str]:
    new_files: list[str] = []
    tokens = output.split("\0")
    idx = 0
    while idx < len(tokens) and tokens[idx]:
        status = tokens[idx]
        idx += 1
        if status.startswith("R"):
            # Rename emits old_path and new_path; not a newly created test file.
            idx += 2
        elif status.startswith("C"):
            # Copy emits old_path and new_path; new_path is a newly created file.
            if idx + 1 < len(tokens) and _is_test_source(tokens[idx + 1]):
                new_files.append(tokens[idx + 1])
            idx += 2
        else:
            if idx < len(tokens):
                path = tokens[idx]
                idx += 1
                if status == "A" and _is_test_source(path):
                    new_files.append(path)
    return new_files


def _parse_numstat_z(output: str, report: _BudgetReport) -> None:
    tokens = output.split("\0")
    idx = 0
    while idx < len(tokens) and tokens[idx]:
        entry = tokens[idx]
        idx += 1
        parts = entry.split("\t", 2)
        if len(parts) < 3:
            continue
        added_s, deleted_s, path = parts
        if not path:
            # Rename entry in -z format: "<add>\t<del>\t\0<old>\0<new>\0".
            if idx + 1 >= len(tokens):
                break
            path = tokens[idx + 1]
            idx += 2
        if not added_s.isdigit() or not deleted_s.isdigit():
            continue
        added, deleted = int(added_s), int(deleted_s)
        if path.startswith("tests/"):
            metrics = report.file_metrics.setdefault(path, _FileMetrics(path=path))
            metrics.lines.added += added
            metrics.lines.removed += deleted
        elif path.startswith(("xllm/", "scripts/")):
            report.prod_lines.added += added
            report.prod_lines.removed += deleted


def _parse_patch(patch: str, report: _BudgetReport) -> None:
    in_header = False
    old_path: str | None = None
    current_path: str | None = None
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            in_header = True
            old_path = None
            current_path = None
            continue
        if in_header:
            if line.startswith("--- a/"):
                old_path = line[6:]
            elif line.startswith("--- /dev/null"):
                old_path = None
            elif line.startswith("+++ b/"):
                current_path = line[6:]
            elif line.startswith("+++ /dev/null"):
                # Keep old_path so removed cases/cc_tests in deleted files are counted.
                current_path = old_path
            elif line.startswith("@@ "):
                in_header = False
            continue
        if line.startswith("@@ ") or current_path is None:
            continue
        if line and line[0] in ("+", "-"):
            metrics = report.file_metrics.setdefault(current_path, _FileMetrics(path=current_path))
            _record_test_line(metrics, current_path, line[1:], is_add=(line[0] == "+"))


def _collect_untracked_tests(repo_root: Path, report: _BudgetReport) -> None:
    untracked = _run_git(
        ["-c", "core.quotepath=false", "ls-files", "-z", "--others", "--exclude-standard", "--", "tests/"],
        repo_root,
    )
    for rel_path in untracked.split("\0"):
        if not rel_path:
            continue
        full_path = repo_root / rel_path
        if not full_path.is_file():
            continue
        if _is_test_source(rel_path) and rel_path not in report.new_test_files:
            report.new_test_files.append(rel_path)
        try:
            raw = full_path.read_bytes()
        except OSError:
            continue
        if b"\0" in raw:
            continue
        lines = raw.decode("utf-8", errors="ignore").splitlines()
        metrics = report.file_metrics.setdefault(rel_path, _FileMetrics(path=rel_path))
        metrics.lines.added += len(lines)
        for body in lines:
            _record_test_line(metrics, rel_path, body, is_add=True)


def _collect_report(
    repo_root: Path,
    diff_args: Sequence[str],
    scope: str,
    include_untracked: bool,
) -> _BudgetReport:
    report = _BudgetReport(scope=scope)

    name_status = _run_git([*_GIT_DIFF_PREFIX, "--name-status", "-z", *diff_args, "--", "tests/"], repo_root)
    report.new_test_files.extend(_parse_name_status_z(name_status))

    numstat = _run_git(
        [*_GIT_DIFF_PREFIX, "--numstat", "-z", *diff_args, "--", "tests/", "xllm/", "scripts/"],
        repo_root,
    )
    _parse_numstat_z(numstat, report)

    patch = _run_git([*_GIT_DIFF_PREFIX, "--unified=0", "--no-color", *diff_args, "--", "tests/"], repo_root)
    _parse_patch(patch, report)

    if include_untracked:
        _collect_untracked_tests(repo_root, report)

    return report


def _format_report(
    report: _BudgetReport,
    max_new_files: int,
    max_new_cc_tests: int,
    max_new_cases: int,
    max_test_lines: int,
) -> tuple[str, list[str]]:
    test_lines = report.total("lines")
    cases = report.total("cases")
    cc_tests = report.total("cc_tests")
    parametrize = report.total("parametrize")

    violations: list[str] = []
    if len(report.new_test_files) > max_new_files:
        violations.append(f"new test files: {len(report.new_test_files)} (budget <= {max_new_files})")
    if cc_tests.net > max_new_cc_tests:
        violations.append(f"net new cc_test targets: {cc_tests.net} (budget <= {max_new_cc_tests})")
    if cases.net > max_new_cases:
        violations.append(f"net new test cases: {cases.net} (budget <= {max_new_cases})")
    if test_lines.net > max_test_lines:
        violations.append(f"net added lines in tests/: {test_lines.net} (budget <= {max_test_lines})")

    prod_summary = f"+{report.prod_lines.added}/-{report.prod_lines.removed}"
    if report.prod_lines.added > 0 and test_lines.net > 0:
        ratio = test_lines.net / report.prod_lines.added
        prod_summary = f"{prod_summary} (net test / prod added: {ratio:.2f}x)"

    lines: list[str] = [
        f"xLLM Test Budget Audit ({report.scope})",
        f"  new test files     : {len(report.new_test_files)} (budget <= {max_new_files})",
        f"  net cc_test targets: {cc_tests.net} (+{cc_tests.added}/-{cc_tests.removed}, budget <= {max_new_cc_tests})",
        f"  net test cases     : {cases.net} (+{cases.added}/-{cases.removed}, budget <= {max_new_cases})",
        f"  net parametrize    : {parametrize.net} (note: parametrized rows count toward the case budget)",
        f"  tests/ lines       : +{test_lines.added}/-{test_lines.removed}"
        f" (net {test_lines.net}, budget <= {max_test_lines})",
        f"  prod lines         : {prod_summary}",
    ]

    if report.new_test_files:
        lines.append("  added test files:")
        for path in sorted(report.new_test_files):
            lines.append(f"    - {path}")

    top_files = sorted(
        (m for m in report.file_metrics.values() if m.lines.added > 0 or m.cases.added > 0),
        key=lambda m: (m.lines.added - m.lines.removed, m.lines.added),
        reverse=True,
    )[:10]
    if top_files:
        lines.append("  top modified test files:")
        for m in top_files:
            lines.append(
                f"    - {m.path}: +{m.lines.added}/-{m.lines.removed} lines, "
                f"net_cases={m.cases.net} (+{m.cases.added}/-{m.cases.removed})"
            )

    if violations:
        lines.append("Status: OVER BUDGET (AGENTS.md#test-scope)")
        for item in violations:
            lines.append(f"  ! {item}")
        lines.append(
            "Action: consolidate/remove redundant tests or justify each distinct failure mode in the PR description."
        )
    elif parametrize.net > 0:
        lines.append("Status: WITHIN BUDGET (manual check needed: parametrize added; rows count toward case budget)")
    else:
        lines.append("Status: WITHIN BUDGET (AGENTS.md#test-scope)")

    return "\n".join(lines), violations


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit unit-test growth in a Git diff against AGENTS.md#test-scope. "
            "By default, audits merge-base..working-tree (committed + uncommitted + untracked tests/)."
        )
    )
    parser.add_argument("--base", default=None, help="Base commit/ref for merge-base range diff (base...head).")
    parser.add_argument("--head", default=None, help="Head commit/ref for range diff (default: HEAD when --base set).")
    parser.add_argument("--staged", action="store_true", help="Inspect staged changes only.")
    parser.add_argument(
        "--working-tree",
        action="store_true",
        help="Inspect working tree (staged + unstaged + untracked tests/) against HEAD only.",
    )
    parser.add_argument("--max-new-files", type=int, default=0, help="Budget for new test files (default: 0).")
    parser.add_argument(
        "--max-new-cc-tests",
        type=int,
        default=0,
        help="Budget for net new cc_test targets (default: 0).",
    )
    parser.add_argument("--max-new-cases", type=int, default=3, help="Budget for net new test cases (default: 3).")
    parser.add_argument(
        "--max-test-lines",
        type=int,
        default=250,
        help="Budget for net added lines in tests/ (default: 250).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 when the diff exceeds the routine test budget.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.staged and args.working_tree:
        print("error: --staged and --working-tree are mutually exclusive", file=sys.stderr)
        return 2
    if (args.staged or args.working_tree) and (args.base is not None or args.head is not None):
        print("error: --staged and --working-tree cannot be combined with --base or --head", file=sys.stderr)
        return 2
    try:
        repo_root = _repo_root()
        diff_args, scope, include_untracked = _resolve_diff_args(
            repo_root=repo_root,
            base=args.base,
            head=args.head,
            staged=args.staged,
            working_tree=args.working_tree,
        )
        report = _collect_report(
            repo_root=repo_root,
            diff_args=diff_args,
            scope=scope,
            include_untracked=include_untracked,
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    summary, violations = _format_report(
        report=report,
        max_new_files=args.max_new_files,
        max_new_cc_tests=args.max_new_cc_tests,
        max_new_cases=args.max_new_cases,
        max_test_lines=args.max_test_lines,
    )
    print(summary)
    if args.strict and violations:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
