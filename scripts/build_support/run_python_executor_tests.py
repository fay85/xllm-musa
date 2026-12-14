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

"""Parallel self-verifying pytest runner for ``python_executor_test``.

``tests/python/`` contains 150+ test files (5,600+ cases), of which the vast
majority are pure-CPU unit/mock suites that do not require an NPU, while a
smaller subset exercises real Ascend NPU kernels or multi-device paths. Running
everything in a single serial pytest process takes 10+ minutes in CI.

This runner accelerates ``python_executor_test`` with zero persistent state and
zero risk of silently skipping NPU tests:

1. Statically separates files with hard NPU markers (``_HARD_NPU_PY_RE``) from
   CPU-candidate files.
2. Runs CPU-candidate files in parallel across balanced pytest shards with
   ``TORCH_DEVICE_BACKEND_AUTOLOAD=0`` and ``ASCEND_RT_VISIBLE_DEVICES=""``,
   while concurrently running hard-NPU files on the NPU lane.
3. Inspects each CPU shard's JUnit XML: any file that had a skip, failure,
   error, or zero collected tests on CPU is automatically promoted to the NPU
   lane to re-run under the caller's full NPU environment.
4. On the NPU lane:
   - If ``ASCEND_RT_VISIBLE_DEVICES`` is explicitly set, strictly respects those
     dies (sharding single-die NPU files across them when >= 2 dies are listed).
   - If ``ASCEND_RT_VISIBLE_DEVICES`` is unset, probes ``npu-smi info`` to
     automatically discover healthy (``Health == OK``), process-free, low-HBM
     dies visible in the container—using all healthy idle cards automatically on
     dedicated CI hosts while safely skipping occupied or alarm dies on shared
     dev machines. Falls back to a single worker using the caller's untouched
     environment if ``npu-smi`` is unavailable or no idle dies are found.
   - Multi-device files always run serially after single-die shards with all
     selected healthy dies visible.
   - ``XLLM_PYTHON_TEST_NPU_WORKERS`` caps the number of NPU workers (setting it
     to ``1`` forces serial single-worker NPU execution without probing).
5. Set ``XLLM_PYTHON_TEST_SERIAL=1`` to delegate verbatim to legacy serial
   ``python -m pytest -q``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.logger import logger  # noqa: E402

_HARD_NPU_PY_RE = re.compile(
    r"importorskip\s*\(\s*['\"]torch_npu"
    r"|torch\.npu\.is_available"
    r"|torch\.npu\.synchronize"
    r"|torch\.npu\.NPUGraph"
    r"|\b_npu_ready\b"
    r"|\bXLLM_BATCH_TEST_BINARY\b"
    r"|_npu\.py$|_nz_bytes\.py$"
)

_MULTI_DEVICE_PY_RE = re.compile(
    r"\bworld_size\b|\bWORLD_SIZE\b|mp\.spawn|init_process_group|ProcessGroup"
    r"|device_count\(\)\s*[><=]+\s*[2-9]|npu:[1-9]|engram_pd|TwoRank|MultiDevice|multi_device"
)

# Heavier pure-CPU files given higher bin-packing weight so they start first in
# dedicated early shards rather than forming a straggler tail.
_HEAVY_CPU_WEIGHT_BONUS: dict[str, int] = {
    "test_joyov2_refiner_sp.py": 500_000,
    "test_moe_global_dp_prepare.py": 300_000,
    "test_moe_all_to_all.py": 300_000,
    "test_collectives.py": 250_000,
    "test_glm52_indexer_cp.py": 200_000,
}

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_MAX_IDLE_HBM_RATIO = 0.20
_MAX_IDLE_AICORE_PCT = 10
_MEM_RATIO_RE = re.compile(r"(\d+)\s*/\s*(\d+)")


@dataclasses.dataclass
class ShardOutcome:
    label: str
    files: list[Path]
    returncode: int
    tests: int
    clean_tests: int
    failures: int
    errors: int
    skipped: int
    elapsed: float
    stdout: str
    stderr: str
    promoted_files: list[Path] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class _NpuChipStatus:
    npu_id: int
    chip_id: int
    phy_id: int
    health_ok: bool
    aicore_pct: int
    hbm_used_mb: int
    hbm_total_mb: int


def _is_ignored_test_path(path: Path, root: Path) -> bool:
    rel_parts = path.relative_to(root).parts[:-1]
    return any(part == "__pycache__" or part.startswith(".") for part in rel_parts)


def discover_python_test_files(target: Path) -> list[Path]:
    """Discover pytest files matching pytest's default ``test_*.py`` / ``*_test.py``."""
    candidates = set(target.rglob("test_*.py")) | set(target.rglob("*_test.py"))
    return sorted(p for p in candidates if p.is_file() and not _is_ignored_test_path(p, target))


def classify_python_test_files(test_files: Sequence[Path]) -> tuple[list[Path], list[Path]]:
    """Split ``test_files`` into ``(cpu_candidates, hard_npu_files)``."""
    cpu_candidates: list[Path] = []
    hard_npu_files: list[Path] = []
    for path in sorted(test_files):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            hard_npu_files.append(path)
            continue
        if _HARD_NPU_PY_RE.search(path.name) or _HARD_NPU_PY_RE.search(text):
            hard_npu_files.append(path)
        else:
            cpu_candidates.append(path)
    return cpu_candidates, hard_npu_files


def split_multi_device_files(test_files: Sequence[Path]) -> tuple[list[Path], list[Path]]:
    """Split NPU files into ``(single_die_files, multi_device_files)``."""
    single_die: list[Path] = []
    multi_device: list[Path] = []
    for path in sorted(test_files):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            multi_device.append(path)
            continue
        if _MULTI_DEVICE_PY_RE.search(path.name) or _MULTI_DEVICE_PY_RE.search(text):
            multi_device.append(path)
        else:
            single_die.append(path)
    return single_die, multi_device


def partition_balanced_shards(files: Sequence[Path], num_shards: int) -> list[list[Path]]:
    """Greedy LPT bin-packing of test files across ``num_shards`` shards."""
    if not files:
        return []
    shard_count = max(1, min(num_shards, len(files)))

    def _weight(path: Path) -> int:
        try:
            size = path.stat().st_size
        except OSError:
            size = 4096
        return size + _HEAVY_CPU_WEIGHT_BONUS.get(path.name, 0)

    weighted = sorted(files, key=lambda p: (-_weight(p), p.name))
    buckets: list[list[Path]] = [[] for _ in range(shard_count)]
    loads = [0] * shard_count
    for path in weighted:
        idx = min(range(shard_count), key=lambda i: (loads[i], len(buckets[i])))
        buckets[idx].append(path)
        loads[idx] += _weight(path)
    return [b for b in buckets if b]


def _parse_junit_xml(xml_path: Path, shard_files: Sequence[Path]) -> tuple[int, int, int, int, int, list[Path]]:
    """Parse pytest JUnit XML and identify any files with skips/failures/errors.

    Returns ``(total_tests, clean_tests, failures, errors, skipped, promoted_files)``.
    """
    if not xml_path.is_file():
        return 0, 0, 0, 0, 0, list(shard_files)

    try:
        root = ET.parse(xml_path).getroot()
    except (OSError, ET.ParseError):
        return 0, 0, 0, 0, 0, list(shard_files)

    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    total_tests = 0
    total_failures = 0
    total_errors = 0
    total_skipped = 0
    for suite in suites:
        total_tests += int(suite.get("tests", "0"))
        total_failures += int(suite.get("failures", "0"))
        total_errors += int(suite.get("errors", "0"))
        total_skipped += int(suite.get("skipped", "0"))

    stem_to_file: dict[str, Path] = {}
    has_stem_collision = False
    for path in shard_files:
        if path.stem in stem_to_file:
            has_stem_collision = True
        stem_to_file[path.stem] = path

    if has_stem_collision:
        if total_failures > 0 or total_errors > 0 or total_skipped > 0 or total_tests == 0:
            return total_tests, 0, total_failures, total_errors, total_skipped, list(shard_files)
        return total_tests, total_tests, 0, 0, 0, []

    seen_stems: set[str] = set()
    flagged_stems: set[str] = set()
    passed_per_stem: dict[str, int] = {}
    unmatched_issue = False

    def _match_stem(classname: str, name: str) -> str | None:
        for raw in (classname, name):
            if not raw:
                continue
            for token in re.split(r"[./:\\]", raw):
                if token in stem_to_file:
                    return token
        return None

    for case in root.findall(".//testcase"):
        stem = _match_stem(case.get("classname", ""), case.get("name", ""))
        if stem is not None:
            seen_stems.add(stem)
        has_issue = (
            case.find("skipped") is not None or case.find("failure") is not None or case.find("error") is not None
        )
        if has_issue:
            if stem is not None:
                flagged_stems.add(stem)
            else:
                unmatched_issue = True
        elif stem is not None:
            passed_per_stem[stem] = passed_per_stem.get(stem, 0) + 1

    if unmatched_issue:
        return total_tests, 0, total_failures, total_errors, total_skipped, list(shard_files)

    # Also promote any file in the shard that produced zero testcases (e.g.,
    # module-level skip or collection error that omitted a testcase node).
    for stem in stem_to_file:
        if stem not in seen_stems:
            flagged_stems.add(stem)

    clean_tests = sum(count for stem, count in passed_per_stem.items() if stem not in flagged_stems)
    promoted = [stem_to_file[s] for s in sorted(flagged_stems)]
    return total_tests, clean_tests, total_failures, total_errors, total_skipped, promoted


def _resolve_cpu_workers(env: Mapping[str, str], file_count: int) -> int:
    raw = env.get("XLLM_PYTHON_TEST_CPU_WORKERS", "").strip()
    if raw:
        try:
            return max(1, min(int(raw), max(1, file_count)))
        except ValueError:
            pass
    default_workers = min(16, max(2, (os.cpu_count() or 4) // 4))
    return max(1, min(default_workers, max(1, file_count)))


def _parse_optional_positive_int(raw: str) -> int | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        value = int(stripped)
    except ValueError:
        return None
    return max(1, value)


def _parse_npu_smi_mapping(mapping_output: str) -> dict[tuple[int, int], str]:
    """Parse ``npu-smi info -m`` into ``{(npu_id, chip_id): logic_id_str}``."""
    mapping: dict[tuple[int, int], str] = {}
    for line in mapping_output.splitlines():
        tokens = line.split()
        if len(tokens) < 4:
            continue
        if tokens[0].isdigit() and tokens[1].isdigit() and tokens[2].isdigit():
            mapping[(int(tokens[0]), int(tokens[1]))] = tokens[2]
    return mapping


def _parse_npu_smi_idle_dies(
    info_output: str,
    mapping_output: str = "",
    mounted_davinci_ids: Sequence[int] | None = None,
) -> list[str]:
    """Parse ``npu-smi info`` output and return healthy, idle logical device IDs.

    Handles both multi-chip A3 (``NPU`` + ``Chip Phy-ID``) and single-chip 910B
    tables, as well as process rows whose process-name column is blank.
    """
    chips: list[_NpuChipStatus] = []
    busy_chips: set[tuple[int, int]] = set()
    busy_npus: set[int] = set()

    in_process_section = False
    pending_header: tuple[int, bool] | None = None

    for raw_line in info_output.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        if "Process id" in line:
            in_process_section = True
            pending_header = None
            continue

        parts = [cell.strip() for cell in line.strip("|").split("|")]
        if not in_process_section:
            if len(parts) < 3:
                continue
            col0 = parts[0].split()
            if pending_header is None:
                # Top row of a chip block: "| <npu_id> <name> | <health> | ... |"
                if len(col0) >= 2 and col0[0].isdigit() and parts[1].isalpha():
                    pending_header = (int(col0[0]), parts[1].upper() == "OK")
                continue

            npu_id, health_ok = pending_header
            pending_header = None
            # Second row of a chip block: "| <chip_id> [<phy_id>] | <bus> | <aicore> ... <used> / <total> |"
            if not col0 or not col0[0].isdigit():
                continue
            chip_id = int(col0[0])
            phy_id = int(col0[1]) if len(col0) >= 2 and col0[1].isdigit() else npu_id
            col2_tokens = parts[2].split()
            aicore = int(col2_tokens[0]) if col2_tokens and col2_tokens[0].isdigit() else 0
            ratios = _MEM_RATIO_RE.findall(parts[2])
            if ratios:
                hbm_used_mb, hbm_total_mb = int(ratios[-1][0]), int(ratios[-1][1])
            else:
                hbm_used_mb, hbm_total_mb = 0, 0
            chips.append(
                _NpuChipStatus(
                    npu_id=npu_id,
                    chip_id=chip_id,
                    phy_id=phy_id,
                    health_ok=health_ok,
                    aicore_pct=aicore,
                    hbm_used_mb=hbm_used_mb,
                    hbm_total_mb=hbm_total_mb,
                )
            )
            continue

        # Process table row: "| <npu> [<chip>] | <pid> | <name_or_blank> | <mem> |"
        if len(parts) >= 4 and parts[1].isdigit():
            col0 = parts[0].split()
            if len(col0) >= 2 and col0[0].isdigit() and col0[1].isdigit():
                busy_chips.add((int(col0[0]), int(col0[1])))
            elif len(col0) == 1 and col0[0].isdigit():
                busy_npus.add(int(col0[0]))

    if not chips:
        return []

    chip_to_logic = _parse_npu_smi_mapping(mapping_output)
    mounted_set = set(mounted_davinci_ids) if mounted_davinci_ids is not None else None
    mounted_sorted = sorted(mounted_set) if mounted_set is not None else None
    phy_to_mounted_logic = {phy: str(idx) for idx, phy in enumerate(mounted_sorted)} if mounted_sorted else {}

    idle_dies: list[str] = []
    seen: set[str] = set()
    for chip in chips:
        if not chip.health_ok:
            continue
        if chip.npu_id in busy_npus or (chip.npu_id, chip.chip_id) in busy_chips:
            continue
        if chip.aicore_pct >= _MAX_IDLE_AICORE_PCT:
            continue
        if chip.hbm_total_mb > 0 and (chip.hbm_used_mb / chip.hbm_total_mb) >= _MAX_IDLE_HBM_RATIO:
            continue
        if mounted_set is not None and chip.phy_id not in mounted_set:
            continue
        logic_id = chip_to_logic.get((chip.npu_id, chip.chip_id))
        if logic_id is None:
            logic_id = phy_to_mounted_logic.get(chip.phy_id, str(chip.phy_id))
        if logic_id not in seen:
            seen.add(logic_id)
            idle_dies.append(logic_id)

    idle_dies.sort(key=int)
    return idle_dies


def _mounted_davinci_ids() -> list[int] | None:
    davinci = sorted(
        int(p.name[len("davinci") :]) for p in Path("/dev").glob("davinci[0-9]*") if p.name[len("davinci") :].isdigit()
    )
    return davinci if davinci else None


def _discover_idle_npu_dies() -> list[str]:
    """Query ``npu-smi`` for healthy, process-free NPU logical IDs in this container."""
    try:
        info = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    if info.returncode != 0 or not info.stdout:
        return []

    mapping_stdout = ""
    try:
        mapping = subprocess.run(["npu-smi", "info", "-m"], capture_output=True, text=True, timeout=5)
        if mapping.returncode == 0:
            mapping_stdout = mapping.stdout
    except (OSError, subprocess.SubprocessError):
        pass

    return _parse_npu_smi_idle_dies(info.stdout, mapping_stdout, _mounted_davinci_ids())


def _resolve_npu_dies(env: Mapping[str, str]) -> tuple[bool, list[str]]:
    """Return ``(npu_disabled, selected_dies)``.

    - Explicit ``ASCEND_RT_VISIBLE_DEVICES`` is strictly honored.
    - When ``ASCEND_RT_VISIBLE_DEVICES`` is unset (and
      ``XLLM_PYTHON_TEST_NPU_WORKERS != 1``), automatically discovers all
      healthy, idle dies via ``npu-smi`` so dedicated CI hosts use every card
      without configuration while shared dev hosts automatically skip busy or
      alarm cards.
    - ``XLLM_PYTHON_TEST_NPU_WORKERS`` optionally caps the die count (``1``
      forces serial single-worker NPU execution).
    """
    req = _parse_optional_positive_int(env.get("XLLM_PYTHON_TEST_NPU_WORKERS", ""))
    visible_raw = env.get("ASCEND_RT_VISIBLE_DEVICES")
    if visible_raw is not None:
        stripped = visible_raw.strip()
        if not stripped:
            return True, []
        dies = [d.strip() for d in stripped.split(",") if d.strip()]
        if req == 1:
            return False, []
        if req is not None:
            dies = dies[:req]
        return False, dies if len(dies) >= 2 else []

    if req == 1:
        return False, []

    idle_dies = _discover_idle_npu_dies()
    if not idle_dies:
        return False, []

    max_auto_dies = req if req is not None else max(8, (os.cpu_count() or 8) // 8)
    selected = idle_dies[:max_auto_dies]
    return False, selected


def _build_cpu_env(base_env: Mapping[str, str]) -> dict[str, str]:
    env = dict(base_env)
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["ASCEND_RT_VISIBLE_DEVICES"] = ""
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    return env


def _run_pytest_shard(
    label: str,
    files: Sequence[Path],
    env: Mapping[str, str],
    xml_path: Path,
    cache_dir: Path,
    extra_pytest_args: Sequence[str],
    *,
    self_verify: bool = False,
) -> ShardOutcome:
    started = time.monotonic()
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-o",
        f"cache_dir={cache_dir}",
        "-o",
        "junit_family=legacy",
        f"--junitxml={xml_path}",
        *extra_pytest_args,
        *(str(f) for f in files),
    ]
    completed = subprocess.run(cmd, env=dict(env), capture_output=True, text=True)
    elapsed = time.monotonic() - started
    tests, clean_tests, failures, errors, skipped, flagged = _parse_junit_xml(xml_path, files)

    promoted: list[Path] = []
    if self_verify:
        if completed.returncode != 0 or failures > 0 or errors > 0 or skipped > 0 or tests == 0:
            promoted = flagged if flagged else list(files)

    return ShardOutcome(
        label=label,
        files=list(files),
        returncode=completed.returncode,
        tests=tests,
        clean_tests=clean_tests,
        failures=failures,
        errors=errors,
        skipped=skipped,
        elapsed=elapsed,
        stdout=completed.stdout,
        stderr=completed.stderr,
        promoted_files=promoted,
    )


def _is_batch_failure(outcome: ShardOutcome) -> bool:
    # pytest exit code 5 means all collected items were skipped at module level
    # (e.g. a single MLU-only file skipped on NPU). Treat that as non-failing
    # when there are zero failures/errors; overall run still requires tests > 0.
    if outcome.returncode == 0:
        return False
    if outcome.returncode == 5 and outcome.failures == 0 and outcome.errors == 0:
        return False
    return True


def run_python_executor_tests(
    target: Path,
    extra_pytest_args: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
) -> int:
    environ = dict(os.environ if env is None else env)
    if environ.get("XLLM_PYTHON_TEST_SERIAL", "").strip().lower() in _TRUTHY or not target.is_dir():
        cmd = [sys.executable, "-m", "pytest", "-q", *extra_pytest_args, str(target)]
        return subprocess.run(cmd, env=environ).returncode

    all_files = discover_python_test_files(target)
    if not all_files:
        cmd = [sys.executable, "-m", "pytest", "-q", *extra_pytest_args, str(target)]
        return subprocess.run(cmd, env=environ).returncode

    cpu_candidates, hard_npu = classify_python_test_files(all_files)
    npu_disabled, selected_dies = _resolve_npu_dies(environ)
    npu_env = (
        dict(environ, ASCEND_RT_VISIBLE_DEVICES=",".join(selected_dies))
        if (not npu_disabled and selected_dies and "ASCEND_RT_VISIBLE_DEVICES" not in environ)
        else environ
    )
    cpu_workers = _resolve_cpu_workers(environ, len(cpu_candidates))
    cpu_shards = partition_balanced_shards(cpu_candidates, cpu_workers)

    started_total = time.monotonic()
    logger.info(
        "python_executor_test discovered %d files: %d CPU candidates (%d workers), %d NPU files (dies=%s)",
        len(all_files),
        len(cpu_candidates),
        len(cpu_shards),
        len(hard_npu),
        selected_dies or ["default"] if not npu_disabled else ["cpu-only"],
    )

    cpu_env = _build_cpu_env(environ)
    cpu_outcomes: list[ShardOutcome] = []
    npu_outcomes: list[ShardOutcome] = []
    promoted_files: list[Path] = []

    with tempfile.TemporaryDirectory(prefix="xllm_py_ut_") as tmp_str:
        tmp_dir = Path(tmp_str)

        def _run_npu_batch_list(files_to_run: list[Path], prefix: str) -> list[ShardOutcome]:
            if not files_to_run:
                return []
            outcomes: list[ShardOutcome] = []
            if not npu_disabled and len(selected_dies) >= 2 and len(files_to_run) >= 2:
                single_die_files, multi_dev_files = split_multi_device_files(files_to_run)
                if single_die_files:
                    shards = partition_balanced_shards(single_die_files, len(selected_dies))
                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(shards)) as npu_ex:
                        futs = []
                        for idx, (die, shard) in enumerate(zip(selected_dies, shards)):
                            die_env = dict(npu_env, ASCEND_RT_VISIBLE_DEVICES=die)
                            xml = tmp_dir / f"{prefix}_die{die}_{idx}.xml"
                            cache = tmp_dir / f"cache_{prefix}_die{die}_{idx}"
                            futs.append(
                                npu_ex.submit(
                                    _run_pytest_shard,
                                    f"{prefix}-die{die}",
                                    shard,
                                    die_env,
                                    xml,
                                    cache,
                                    extra_pytest_args,
                                )
                            )
                        for fut in futs:
                            outcomes.append(fut.result())
                if multi_dev_files:
                    xml = tmp_dir / f"{prefix}_multidev.xml"
                    cache = tmp_dir / f"cache_{prefix}_multidev"
                    outcomes.append(
                        _run_pytest_shard(
                            f"{prefix}-multidev",
                            multi_dev_files,
                            npu_env,
                            xml,
                            cache,
                            extra_pytest_args,
                        )
                    )
                return outcomes

            xml = tmp_dir / f"{prefix}_serial.xml"
            cache = tmp_dir / f"cache_{prefix}_serial"
            outcomes.append(_run_pytest_shard(prefix, files_to_run, npu_env, xml, cache, extra_pytest_args))
            return outcomes

        # Run CPU shards and initial hard-NPU lane concurrently.
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(cpu_shards) + 1) as executor:
            npu_future = executor.submit(_run_npu_batch_list, hard_npu, "npu") if hard_npu else None
            cpu_futures = [
                executor.submit(
                    _run_pytest_shard,
                    f"cpu-{idx}",
                    shard,
                    cpu_env,
                    tmp_dir / f"cpu_{idx}.xml",
                    tmp_dir / f"cache_cpu_{idx}",
                    extra_pytest_args,
                    self_verify=not npu_disabled,
                )
                for idx, shard in enumerate(cpu_shards)
            ]

            for fut in concurrent.futures.as_completed(cpu_futures):
                outcome = fut.result()
                cpu_outcomes.append(outcome)
                if outcome.promoted_files:
                    promoted_files.extend(outcome.promoted_files)

            if npu_future is not None:
                npu_outcomes.extend(npu_future.result())

        # Re-run any CPU files that skipped or failed under the caller's real NPU env.
        if promoted_files and not npu_disabled:
            unique_promoted = sorted(set(promoted_files))
            logger.info(
                "python_executor_test promoting %d file(s) with CPU skips/errors to NPU lane: %s",
                len(unique_promoted),
                ", ".join(p.name for p in unique_promoted),
            )
            npu_outcomes.extend(_run_npu_batch_list(unique_promoted, "npu-fallback"))

    total_wall = time.monotonic() - started_total
    failed_outcomes: list[ShardOutcome] = []
    if npu_disabled:
        failed_outcomes.extend(o for o in cpu_outcomes if _is_batch_failure(o))
    failed_outcomes.extend(o for o in npu_outcomes if _is_batch_failure(o))

    cpu_verified_tests = (
        sum(o.tests for o in cpu_outcomes) if npu_disabled else sum(o.clean_tests for o in cpu_outcomes)
    )
    npu_tests = sum(o.tests for o in npu_outcomes)
    npu_skipped = sum(o.skipped for o in npu_outcomes)
    total_tests = cpu_verified_tests + npu_tests

    logger.info(
        "python_executor_test finished in %.2fs (cpu_clean_tests=%d, npu_tests=%d, npu_skipped=%d, promoted=%d)",
        total_wall,
        cpu_verified_tests,
        npu_tests,
        npu_skipped,
        len(set(promoted_files)),
    )

    if failed_outcomes:
        for outcome in failed_outcomes:
            logger.error(
                "python_executor_test failed shard %s (rc=%d, files=%s)",
                outcome.label,
                outcome.returncode,
                [p.name for p in outcome.files],
            )
            if outcome.stdout:
                sys.stderr.write(outcome.stdout)
                if not outcome.stdout.endswith("\n"):
                    sys.stderr.write("\n")
            if outcome.stderr:
                sys.stderr.write(outcome.stderr)
                if not outcome.stderr.endswith("\n"):
                    sys.stderr.write("\n")
        return 1

    if total_tests == 0:
        logger.error("python_executor_test collected zero tests across all shards")
        return 1

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="Python test directory (e.g. tests/python)")
    args, extra = parser.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]
    return run_python_executor_tests(args.target, extra)


if __name__ == "__main__":
    raise SystemExit(main())
