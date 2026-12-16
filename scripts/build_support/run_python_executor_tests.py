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
     dies; otherwise probes ``npu-smi info`` to discover healthy
     (``Health == OK``), process-free, low-HBM dies visible in the container—
     using all healthy idle cards automatically on dedicated CI hosts while
     safely skipping occupied or alarm dies on shared dev machines. Falls back
     to a single worker using the caller's untouched environment if ``npu-smi``
     is unavailable or no idle dies are found.
   - When fewer than 6 dies are available (such as single-die CI containers),
     single-die NPU shards may share a die up to the HBM-safe worker budget
     (10 GB free HBM per worker, capped at 6 workers/die by default) with
     isolated per-worker ``TRITON_CACHE_DIR`` directories so CPU-bound
     Triton/BiShengIR JIT compilation and model-forward tests overlap cleanly
     without OOMing. Oversized fixture-free files are sharded at pytest item
     granularity via an internal ``pytest_collection_modifyitems`` hook so no
     single file bottlenecks the parallel wave.
     When ``XLLM_CACHE_ROOT`` (or ``XLLM_PYTHON_TEST_TRITON_CACHE_DIR``) is
     set and ``TRITON_CACHE_DIR`` is unset, per-slot caches persist across
     runs under ``<cache_base>/<toolchain_sig>/slot_<idx>`` with LRU pruning
     (disable with ``XLLM_PYTHON_TEST_TRITON_CACHE_DIR=0``).
     Multi-device files always run serially after single-die shards with all
     selected healthy dies visible.
   - ``XLLM_PYTHON_TEST_NPU_WORKERS`` caps total NPU workers (``1`` forces
     serial single-worker NPU execution without probing);
     ``XLLM_PYTHON_TEST_NPU_WORKERS_PER_DIE`` overrides per-die sharing.
5. Set ``XLLM_PYTHON_TEST_SERIAL=1`` to delegate verbatim to legacy serial
   ``python -m pytest -q``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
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
    r"\bWORLD_SIZE\b|mp\.spawn|init_process_group|ProcessGroup"
    r"|device_count\(\)\s*[><=]+\s*[2-9]|npu:[1-9]|TwoRank|MultiDevice|multi_device"
)

# Heavier CPU and NPU test files given higher bin-packing weight so they start
# first in dedicated early shards rather than forming a straggler tail.
_HEAVY_TEST_WEIGHT_BONUS: dict[str, int] = {
    # Heavy pure-CPU suites
    "test_joyov2_refiner_sp.py": 500_000,
    "test_moe_global_dp_prepare.py": 300_000,
    "test_moe_all_to_all.py": 300_000,
    "test_collectives.py": 250_000,
    "test_glm52_indexer_cp.py": 200_000,
    # Heavy NPU/Triton-JIT suites (proportional to compile + execution time)
    "test_deepseek_v41_chunked_prefill.py": 2_000_000,
    "test_deepseek_v41_prefix_accuracy.py": 900_000,
    "test_deepseek_v41_compressor_triton.py": 1_000_000,
    "test_deepseek_v41_engram.py": 750_000,
    "test_dcp_packed_a2a.py": 700_000,
    "test_deepseek_v41_engram_pd.py": 450_000,
    "test_chunk_gated_delta_rule_tilelang.py": 450_000,
    "test_glm5_next_kpool_fused_npu.py": 350_000,
    "test_smla_window_pack.py": 350_000,
    "test_deepseek_v41_model.py": 300_000,
}

# Monolithic fixture-free heavy files sharded at pytest item granularity across
# workers so one huge file does not dominate wall time while sibling workers idle.
_ITEM_SHARDS_ENV = "XLLM_PYTEST_ITEM_SHARDS"
_ITEM_SHARD_PLUGIN = "scripts.build_support.run_python_executor_tests"
_NPU_ITEM_SHARD_FILES = frozenset(
    {
        "test_deepseek_v41_chunked_prefill.py",
        "test_deepseek_v41_prefix_accuracy.py",
    }
)
_CPU_ITEM_SHARD_FILES = frozenset({"test_joyov2_refiner_sp.py"})
_CPU_ITEM_SHARD_FACTOR = 4

# Conservative allowlist of CPU-lane skip messages that are provably unrelated
# to disabling NPU autoload (e.g. CUDA/FlashInfer-only or unset optional env vars).
_NPU_SKIP_MENTION_RE = re.compile(r"\b(?:npu|ascend|cann|torch_npu|hccl|aclnn)\b", re.IGNORECASE)
_KNOWN_NON_NPU_SKIP_RE = re.compile(
    r"\brequire(?:s)?\s+(?:CUDA|MLU|MUSA)\b"
    r"|\bCUDA\s+is\s+required\b"
    r"|\bFlashInfer\s+(?:is\s+not\s+installed|tests\s+require\s+CUDA)\b"
    r"|\bset\s+XLLM_[A-Z0-9_]+\b"
    r"|\breal\s+checkpoint\s+not\s+configured\b",
    re.IGNORECASE,
)

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_MAX_IDLE_HBM_RATIO = 0.20
_MAX_IDLE_AICORE_PCT = 10
_HBM_BUDGET_PER_NPU_WORKER_MB = 10_000
_DEFAULT_MAX_WORKERS_PER_DIE = 6
_DEFAULT_MAX_SHARED_NPU_WORKERS = 6
_NPU_PROBE_RETRY_COUNT = 3
_NPU_PROBE_RETRY_DELAY_SEC = 1.0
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


@dataclasses.dataclass(frozen=True)
class _NpuDieInfo:
    logic_id: str
    is_idle: bool
    free_hbm_mb: int
    health_ok: bool = True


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
        return size + _HEAVY_TEST_WEIGHT_BONUS.get(path.name, 0)

    weighted = sorted(files, key=lambda p: (-_weight(p), p.name))
    buckets: list[list[Path]] = [[] for _ in range(shard_count)]
    loads = [0] * shard_count
    for path in weighted:
        idx = min(range(shard_count), key=lambda i: (loads[i], len(buckets[i])))
        buckets[idx].append(path)
        loads[idx] += _weight(path)
    return [b for b in buckets if b]


def pytest_collection_modifyitems(config: object, items: list[object]) -> None:
    """Pytest plugin hook that keeps a deterministic modulo slice for split files."""
    raw = os.environ.get(_ITEM_SHARDS_ENV, "").strip()
    if not raw:
        return
    try:
        spec = json.loads(raw)
    except ValueError:
        return
    if not isinstance(spec, dict) or not spec:
        return

    grouped: dict[str, list[object]] = {}
    passthrough: list[object] = []
    for item in items:
        item_path = getattr(item, "path", None)
        resolved = str(Path(str(item_path)).resolve()) if item_path is not None else ""
        if resolved in spec:
            grouped.setdefault(resolved, []).append(item)
        else:
            passthrough.append(item)

    kept: list[object] = list(passthrough)
    deselected: list[object] = []
    for resolved, file_items in grouped.items():
        pair = spec[resolved]
        if not isinstance(pair, list) or len(pair) != 2:
            kept.extend(file_items)
            continue
        shard_idx, num_shards = int(pair[0]), int(pair[1])
        if num_shards <= 1:
            kept.extend(file_items)
            continue
        ordered = sorted(file_items, key=lambda it: str(getattr(it, "nodeid", "")))
        for idx, item in enumerate(ordered):
            cycle, rem = divmod(idx, num_shards)
            target_slot = rem if (cycle % 2 == 0) else (num_shards - 1 - rem)
            if target_slot == shard_idx:
                kept.append(item)
            else:
                deselected.append(item)

    if deselected:
        hook = getattr(config, "hook", None)
        if hook is not None and hasattr(hook, "pytest_deselected"):
            hook.pytest_deselected(items=deselected)
    items[:] = kept


def _plan_split_shards(
    files: Sequence[Path],
    num_shards: int,
    splittable_names: frozenset[str],
    *,
    reserve_for_splits: bool = False,
    max_split_factor: int | None = None,
) -> list[tuple[list[Path], dict[str, tuple[int, int]]]]:
    """Build per-worker ``(files, item_shards)`` plans with optional item-level splitting."""
    if not files:
        return []
    if num_shards <= 1 or not splittable_names:
        return [(shard, {}) for shard in partition_balanced_shards(files, num_shards)]

    split_files = [p for p in files if p.name in splittable_names]
    whole_files = [p for p in files if p.name not in splittable_names]
    if not split_files:
        return [(shard, {}) for shard in partition_balanced_shards(files, num_shards)]

    if reserve_for_splits:
        plans: list[tuple[list[Path], dict[str, tuple[int, int]]]] = []
        remaining_slots = num_shards
        for sf in split_files:
            max_k = remaining_slots - (1 if whole_files else 0)
            if max_split_factor is not None:
                max_k = min(max_k, max_split_factor)
            k = max(1, max_k)
            if k <= 1:
                whole_files.append(sf)
                continue
            resolved = str(sf.resolve())
            for idx in range(k):
                plans.append(([sf], {resolved: (idx, k)}))
            remaining_slots -= k
        if whole_files:
            for shard in partition_balanced_shards(whole_files, max(1, remaining_slots)):
                plans.append((shard, {}))
        return plans

    # Shared-worker mode (NPU lane): spread every split file across all workers
    # alongside their LPT-balanced share of whole files.
    buckets = partition_balanced_shards(whole_files, num_shards) if whole_files else []
    while len(buckets) < num_shards:
        buckets.append([])
    item_specs: list[dict[str, tuple[int, int]]] = [{} for _ in range(num_shards)]
    k = min(num_shards, max_split_factor) if max_split_factor is not None else num_shards
    k = max(1, k)
    for sf in split_files:
        resolved = str(sf.resolve())
        for idx in range(k):
            buckets[idx].append(sf)
            if k > 1:
                item_specs[idx][resolved] = (idx, k)
    return [(b, spec) for b, spec in zip(buckets, item_specs) if b]


def _is_known_non_npu_skip(reason: str) -> bool:
    if not reason or _NPU_SKIP_MENTION_RE.search(reason):
        return False
    return bool(_KNOWN_NON_NPU_SKIP_RE.search(reason))


def _parse_junit_xml(
    xml_path: Path,
    shard_files: Sequence[Path],
    *,
    optional_stems: frozenset[str] = frozenset(),
) -> tuple[int, int, int, int, int, list[Path]]:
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
        skip_el = case.find("skipped")
        has_fail_or_err = case.find("failure") is not None or case.find("error") is not None
        if has_fail_or_err:
            if stem is not None:
                flagged_stems.add(stem)
            else:
                unmatched_issue = True
        elif skip_el is not None:
            reason = f"{skip_el.get('message', '')} {skip_el.text or ''}"
            if not _is_known_non_npu_skip(reason):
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
        if stem not in seen_stems and stem not in optional_stems:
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


def _parse_npu_smi_dies(
    info_output: str,
    mapping_output: str = "",
    mounted_davinci_ids: Sequence[int] | None = None,
) -> dict[str, _NpuDieInfo]:
    """Parse ``npu-smi info`` output into per-die health, idleness, and free HBM.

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
        return {}

    chip_to_logic = _parse_npu_smi_mapping(mapping_output)
    mounted_set = set(mounted_davinci_ids) if mounted_davinci_ids is not None else None
    if mounted_set is not None and len(chips) == len(mounted_set) and not any(c.phy_id in mounted_set for c in chips):
        # Some container runtimes virtualize npu-smi Phy-IDs to 0..N-1 while keeping
        # host /dev/davinci<N> device names; drop the Phy-ID filter when counts match.
        mounted_set = None
    mounted_sorted = sorted(mounted_set) if mounted_set is not None else None
    phy_to_mounted_logic = {phy: str(idx) for idx, phy in enumerate(mounted_sorted)} if mounted_sorted else {}

    dies: dict[str, _NpuDieInfo] = {}
    for chip in chips:
        if mounted_set is not None and chip.phy_id not in mounted_set:
            continue
        logic_id = chip_to_logic.get((chip.npu_id, chip.chip_id))
        if logic_id is None or (mounted_sorted is not None and int(logic_id) >= len(mounted_sorted)):
            logic_id = phy_to_mounted_logic.get(chip.phy_id, logic_id if logic_id is not None else str(chip.phy_id))
        if logic_id in dies:
            continue
        is_busy = chip.npu_id in busy_npus or (chip.npu_id, chip.chip_id) in busy_chips
        low_hbm_usage = chip.hbm_total_mb <= 0 or (chip.hbm_used_mb / chip.hbm_total_mb) < _MAX_IDLE_HBM_RATIO
        is_idle = chip.health_ok and not is_busy and chip.aicore_pct < _MAX_IDLE_AICORE_PCT and low_hbm_usage
        free_hbm_mb = max(0, chip.hbm_total_mb - chip.hbm_used_mb) if chip.health_ok and chip.hbm_total_mb > 0 else 0
        dies[logic_id] = _NpuDieInfo(
            logic_id=logic_id,
            is_idle=is_idle,
            free_hbm_mb=free_hbm_mb,
            health_ok=chip.health_ok,
        )

    return dies


def _parse_npu_smi_idle_dies(
    info_output: str,
    mapping_output: str = "",
    mounted_davinci_ids: Sequence[int] | None = None,
) -> list[str]:
    """Parse ``npu-smi info`` output and return healthy, idle logical device IDs."""
    dies = _parse_npu_smi_dies(info_output, mapping_output, mounted_davinci_ids)
    return sorted((d.logic_id for d in dies.values() if d.is_idle), key=int)


def _mounted_davinci_ids() -> list[int] | None:
    davinci = sorted(
        int(p.name[len("davinci") :]) for p in Path("/dev").glob("davinci[0-9]*") if p.name[len("davinci") :].isdigit()
    )
    return davinci if davinci else None


def _probe_npu_dies() -> dict[str, _NpuDieInfo]:
    """Query ``npu-smi`` for NPU dies visible in this container."""
    try:
        info = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return {}
    if info.returncode != 0 or not info.stdout:
        return {}

    mapping_stdout = ""
    try:
        mapping = subprocess.run(["npu-smi", "info", "-m"], capture_output=True, text=True, timeout=5)
        if mapping.returncode == 0:
            mapping_stdout = mapping.stdout
    except (OSError, subprocess.SubprocessError):
        pass

    return _parse_npu_smi_dies(info.stdout, mapping_stdout, _mounted_davinci_ids())


def _probe_npu_dies_with_retry(
    probe_fn: Callable[[], dict[str, _NpuDieInfo]] = _probe_npu_dies,
    *,
    retries: int = _NPU_PROBE_RETRY_COUNT,
    delay_sec: float = _NPU_PROBE_RETRY_DELAY_SEC,
) -> dict[str, _NpuDieInfo]:
    """Probe NPU dies with brief retries so recently-exited CTest processes finish tearing down."""
    if probe_fn is _probe_npu_dies and shutil.which("npu-smi") is None:
        return {}
    dies = probe_fn()
    for _ in range(retries):
        if any(d.is_idle for d in dies.values()):
            return dies
        time.sleep(delay_sec)
        dies = probe_fn()
    return dies


def _discover_idle_npu_dies() -> list[str]:
    """Query ``npu-smi`` for healthy, process-free NPU logical IDs in this container."""
    dies = _probe_npu_dies()
    return sorted((d.logic_id for d in dies.values() if d.is_idle), key=int)


def _resolve_npu_dies(
    env: Mapping[str, str],
    *,
    probed_dies: Mapping[str, _NpuDieInfo] | None = None,
) -> tuple[bool, list[str]]:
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

    if probed_dies is None:
        idle_dies = _discover_idle_npu_dies()
    else:
        idle_dies = sorted((d.logic_id for d in probed_dies.values() if d.is_idle), key=int)
        if not idle_dies and len(probed_dies) == 1:
            only_die = next(iter(probed_dies.values()))
            if only_die.health_ok and only_die.free_hbm_mb >= 2 * _HBM_BUDGET_PER_NPU_WORKER_MB:
                logger.info(
                    "python_executor_test single visible die %s reported transient/co-resident activity "
                    "with %d MB free HBM; enabling HBM-budgeted sharing",
                    only_die.logic_id,
                    only_die.free_hbm_mb,
                )
                idle_dies = [only_die.logic_id]
    if not idle_dies:
        return False, []

    max_auto_dies = req if req is not None else max(8, (os.cpu_count() or 8) // 8)
    selected = idle_dies[:max_auto_dies]
    return False, selected


def _resolve_npu_worker_slots(
    env: Mapping[str, str],
    selected_dies: Sequence[str],
    file_count: int,
    *,
    probed_dies: Mapping[str, _NpuDieInfo] | None = None,
    probe_fn: Callable[[], Mapping[str, _NpuDieInfo]] = _probe_npu_dies,
) -> list[str]:
    """Plan per-worker NPU die assignments for single-die NPU shards.

    Returns a list of logical die IDs (length >= 2) to run concurrently, or an
    empty list to fall back to a single serial NPU worker. Workers spread across
    distinct dies first; when fewer than ``_DEFAULT_MAX_SHARED_NPU_WORKERS``
    dies are available, a die is shared only when probed free HBM (or explicit
    ``XLLM_PYTHON_TEST_NPU_WORKERS_PER_DIE``) provides enough headroom.
    """
    if file_count < 2:
        return []

    req = _parse_optional_positive_int(env.get("XLLM_PYTHON_TEST_NPU_WORKERS", ""))
    if req == 1:
        return []

    candidate_dies = list(selected_dies)
    if not candidate_dies:
        visible_raw = env.get("ASCEND_RT_VISIBLE_DEVICES")
        if visible_raw is None:
            return []
        candidate_dies = [d.strip() for d in visible_raw.split(",") if d.strip()]
        if not candidate_dies:
            return []

    explicit_per_die = _parse_optional_positive_int(env.get("XLLM_PYTHON_TEST_NPU_WORKERS_PER_DIE", ""))
    cpu_cap = max(1, (os.cpu_count() or 4) // 4)
    if explicit_per_die is not None:
        max_total = len(candidate_dies) * explicit_per_die
        target_workers = min(req, max_total) if req is not None else max_total
    else:
        need_die_sharing = (req is not None and req > len(candidate_dies)) or (
            req is None and len(candidate_dies) < min(_DEFAULT_MAX_SHARED_NPU_WORKERS, cpu_cap)
        )
        if need_die_sharing:
            die_info = probe_fn() if probed_dies is None else probed_dies
            free_values = [die_info[d].free_hbm_mb for d in candidate_dies if d in die_info]
            if len(free_values) == len(candidate_dies) and free_values:
                hbm_safe_per_die = max(1, min(free_values) // _HBM_BUDGET_PER_NPU_WORKER_MB)
            else:
                hbm_safe_per_die = 1
        else:
            hbm_safe_per_die = 1

        if req is not None:
            target_workers = min(req, len(candidate_dies) * hbm_safe_per_die)
        else:
            per_die = min(_DEFAULT_MAX_WORKERS_PER_DIE, hbm_safe_per_die)
            auto_cap = max(len(candidate_dies), min(_DEFAULT_MAX_SHARED_NPU_WORKERS, cpu_cap))
            target_workers = min(auto_cap, len(candidate_dies) * per_die)

    target_workers = min(target_workers, file_count)
    if target_workers < 2:
        return []
    return [candidate_dies[i % len(candidate_dies)] for i in range(target_workers)]


_TRITON_CACHE_SCHEMA_VERSION = 1
_TRITON_CACHE_MARKER = ".xllm_triton_test_cache"
_DEFAULT_TRITON_CACHE_MAX_ENTRIES = 2
_DISABLE_VALUES = frozenset({"", "0", "false", "no", "none", "off"})


def _dist_version(*names: str) -> str:
    for name in names:
        try:
            ver = importlib.metadata.version(name)
            if ver:
                return ver
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    return "unavailable"


def _ascend_toolchain_sig(env: Mapping[str, str]) -> str:
    ascend_home = (
        env.get("ASCEND_HOME_PATH") or env.get("ASCEND_TOOLKIT_HOME") or env.get("NPU_HOME_PATH") or ""
    ).strip()
    parts = [f"home={ascend_home}"]
    if ascend_home:
        home_path = Path(ascend_home)
        for rel in ("compiler/version.info", "version.info"):
            vf = home_path / rel
            if vf.is_file():
                try:
                    parts.append(f"{rel}={vf.read_text(encoding='utf-8', errors='replace').strip()}")
                except OSError:
                    pass
                break
        for rel in ("bin/bisheng", "compiler/ccec_compiler/bin/bisheng"):
            bf = home_path / rel
            if bf.is_file():
                try:
                    st = bf.stat()
                    parts.append(f"bisheng={bf.resolve()}:{st.st_size}:{st.st_mtime_ns}")
                except OSError:
                    pass
                break
    return "|".join(parts)


def _python_triton_toolchain_sig(env: Mapping[str, str]) -> str:
    """Compute a short SHA-256 fingerprint for the Python/Triton/CANN toolchain."""
    payload = (
        f"schema={_TRITON_CACHE_SCHEMA_VERSION}\n"
        f"arch={platform.machine()}\n"
        f"python={platform.python_version()}\n"
        f"torch={_dist_version('torch')}\n"
        f"torch_npu={_dist_version('torch-npu', 'torch_npu')}\n"
        f"triton={_dist_version('triton-ascend', 'triton')}\n"
        f"ascend={_ascend_toolchain_sig(env)}\n"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _resolve_persistent_triton_cache_base(env: Mapping[str, str]) -> Path | None:
    """Resolve persistent per-slot Triton cache base dir, or ``None`` if disabled/ephemeral."""
    if env.get("TRITON_CACHE_DIR", "").strip():
        return None
    raw = env.get("XLLM_PYTHON_TEST_TRITON_CACHE_DIR")
    if raw is not None:
        val = raw.strip()
        if val.lower() in _DISABLE_VALUES:
            return None
        return Path(os.path.expanduser(val)).resolve()
    ci_cache = env.get("XLLM_CACHE_ROOT", "").strip()
    if ci_cache:
        return (Path(os.path.expanduser(ci_cache)) / "python_test_triton").resolve()
    return None


def _prune_old_triton_cache_roots(cache_base: Path, keep_name: str, max_entries: int) -> None:
    try:
        candidates: list[tuple[float, Path]] = []
        for entry in cache_base.iterdir():
            if not entry.is_dir() or entry.name.startswith(".") or entry.name == keep_name:
                continue
            if not (entry / _TRITON_CACHE_MARKER).is_file():
                continue
            try:
                candidates.append((entry.stat().st_mtime, entry))
            except OSError:
                continue
        excess = len(candidates) + 1 - max_entries
        if excess <= 0:
            return
        candidates.sort(key=lambda item: item[0])
        for _, victim in candidates[:excess]:
            stale_tmp = cache_base / f".prune-{victim.name}-{os.getpid()}-{time.time_ns()}"
            try:
                os.rename(victim, stale_tmp)
                shutil.rmtree(stale_tmp, ignore_errors=True)
            except OSError:
                shutil.rmtree(victim, ignore_errors=True)
    except OSError:
        pass


def _prepare_persistent_triton_cache_root(env: Mapping[str, str]) -> Path | None:
    """Create and return ``<cache_base>/<toolchain_sig>`` or fall back to ``None`` on error."""
    cache_base = _resolve_persistent_triton_cache_base(env)
    if cache_base is None:
        return None
    sig = _python_triton_toolchain_sig(env)
    sig_dir = cache_base / sig
    max_entries = _parse_optional_positive_int(env.get("XLLM_PYTHON_TEST_TRITON_MAX_ENTRIES", "")) or (
        _DEFAULT_TRITON_CACHE_MAX_ENTRIES
    )
    try:
        sig_dir.mkdir(parents=True, exist_ok=True)
        marker = sig_dir / _TRITON_CACHE_MARKER
        if not marker.exists():
            marker.write_text(sig + "\n", encoding="utf-8")
        os.utime(sig_dir, None)
        _prune_old_triton_cache_roots(cache_base, sig, max_entries)
        return sig_dir
    except OSError as exc:
        logger.warning("python_executor_test persistent Triton cache %s unavailable (%s); using temp dir", sig_dir, exc)
        return None


def _worker_triton_cache_dir(persistent_root: Path | None, tmp_dir: Path, prefix: str, slot_name: str) -> str:
    if persistent_root is not None:
        slot_dir = persistent_root / f"slot_{slot_name}"
        try:
            slot_dir.mkdir(parents=True, exist_ok=True)
            return str(slot_dir)
        except OSError:
            pass
    return str(tmp_dir / f"triton_{prefix}_{slot_name}")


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
    item_shards: Mapping[str, tuple[int, int]] | None = None,
) -> ShardOutcome:
    started = time.monotonic()
    shard_env = dict(env)
    plugin_args: list[str] = []
    optional_stems: frozenset[str] = frozenset()
    if item_shards:
        existing_py = shard_env.get("PYTHONPATH", "")
        shard_env["PYTHONPATH"] = f"{_REPO_ROOT}{os.pathsep}{existing_py}" if existing_py else _REPO_ROOT
        shard_env[_ITEM_SHARDS_ENV] = json.dumps({k: [v[0], v[1]] for k, v in item_shards.items()})
        plugin_args = ["-p", _ITEM_SHARD_PLUGIN]
        optional_stems = frozenset(Path(k).stem for k in item_shards)
    else:
        shard_env.pop(_ITEM_SHARDS_ENV, None)

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        *plugin_args,
        "-o",
        f"cache_dir={cache_dir}",
        "-o",
        "junit_family=legacy",
        f"--junitxml={xml_path}",
        *extra_pytest_args,
        *(str(f) for f in files),
    ]
    completed = subprocess.run(cmd, env=shard_env, capture_output=True, text=True)
    elapsed = time.monotonic() - started
    tests, clean_tests, failures, errors, skipped, flagged = _parse_junit_xml(
        xml_path, files, optional_stems=optional_stems
    )

    promoted: list[Path] = []
    if self_verify:
        if flagged:
            promoted = flagged
        elif (completed.returncode != 0 and not (completed.returncode == 5 and failures == 0 and errors == 0)) or (
            tests == 0 and not optional_stems
        ):
            promoted = list(files)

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
    probed_dies_cache: dict[str, _NpuDieInfo] | None = None
    req_npu_workers = _parse_optional_positive_int(environ.get("XLLM_PYTHON_TEST_NPU_WORKERS", ""))
    if "ASCEND_RT_VISIBLE_DEVICES" not in environ and req_npu_workers != 1:
        probed_dies_cache = _probe_npu_dies_with_retry()
    npu_disabled, selected_dies = _resolve_npu_dies(environ, probed_dies=probed_dies_cache)
    npu_env = (
        dict(environ, ASCEND_RT_VISIBLE_DEVICES=",".join(selected_dies))
        if (not npu_disabled and selected_dies and "ASCEND_RT_VISIBLE_DEVICES" not in environ)
        else environ
    )
    cpu_workers = _resolve_cpu_workers(environ, len(cpu_candidates))
    cpu_plans = _plan_split_shards(
        cpu_candidates,
        cpu_workers,
        _CPU_ITEM_SHARD_FILES,
        reserve_for_splits=True,
        max_split_factor=_CPU_ITEM_SHARD_FACTOR,
    )

    visible_dies_for_log = selected_dies or [
        d.strip() for d in environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",") if d.strip()
    ]
    started_total = time.monotonic()
    logger.info(
        "python_executor_test discovered %d files: %d CPU candidates (%d workers), %d NPU files (dies=%s)",
        len(all_files),
        len(cpu_candidates),
        len(cpu_plans),
        len(hard_npu),
        visible_dies_for_log or ["default"] if not npu_disabled else ["cpu-only"],
    )

    cpu_env = _build_cpu_env(environ)
    cpu_outcomes: list[ShardOutcome] = []
    npu_outcomes: list[ShardOutcome] = []
    promoted_files: list[Path] = []

    def _get_probed_dies() -> dict[str, _NpuDieInfo]:
        nonlocal probed_dies_cache
        if probed_dies_cache is None:
            probed_dies_cache = _probe_npu_dies()
        return probed_dies_cache

    persistent_triton_root = _prepare_persistent_triton_cache_root(environ) if not npu_disabled else None
    if persistent_triton_root is not None:
        logger.info("python_executor_test using persistent Triton cache: %s", persistent_triton_root)

    with tempfile.TemporaryDirectory(prefix="xllm_py_ut_") as tmp_str:
        tmp_dir = Path(tmp_str)

        def _run_npu_batch_list(files_to_run: list[Path], prefix: str) -> list[ShardOutcome]:
            if not files_to_run:
                return []
            outcomes: list[ShardOutcome] = []
            single_die_files, multi_dev_files = split_multi_device_files(files_to_run)
            worker_slots = (
                _resolve_npu_worker_slots(environ, selected_dies, len(single_die_files), probe_fn=_get_probed_dies)
                if not npu_disabled
                else []
            )
            if len(worker_slots) >= 2:
                npu_plans = _plan_split_shards(single_die_files, len(worker_slots), _NPU_ITEM_SHARD_FILES)
                logger.info(
                    "python_executor_test running %s single-die lane across %d worker(s) on dies=%s "
                    "(%d single-die, %d multi-device)",
                    prefix,
                    len(npu_plans),
                    worker_slots[: len(npu_plans)],
                    len(single_die_files),
                    len(multi_dev_files),
                )
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(npu_plans)) as npu_ex:
                    futs = []
                    for idx, (die, (shard, item_spec)) in enumerate(zip(worker_slots, npu_plans)):
                        die_env = dict(npu_env, ASCEND_RT_VISIBLE_DEVICES=die)
                        die_env.setdefault(
                            "TRITON_CACHE_DIR",
                            _worker_triton_cache_dir(persistent_triton_root, tmp_dir, prefix, str(idx)),
                        )
                        die_env.setdefault("TOKENIZERS_PARALLELISM", "false")
                        xml = tmp_dir / f"{prefix}_w{idx}_die{die}.xml"
                        cache = tmp_dir / f"cache_{prefix}_w{idx}_die{die}"
                        futs.append(
                            npu_ex.submit(
                                _run_pytest_shard,
                                f"{prefix}-w{idx}-die{die}",
                                shard,
                                die_env,
                                xml,
                                cache,
                                extra_pytest_args,
                                item_shards=item_spec or None,
                            )
                        )
                    for fut in futs:
                        outcomes.append(fut.result())
                if multi_dev_files:
                    multidev_env = dict(npu_env)
                    if persistent_triton_root is not None:
                        multidev_env.setdefault(
                            "TRITON_CACHE_DIR",
                            _worker_triton_cache_dir(persistent_triton_root, tmp_dir, prefix, "multidev"),
                        )
                    xml = tmp_dir / f"{prefix}_multidev.xml"
                    cache = tmp_dir / f"cache_{prefix}_multidev"
                    outcomes.append(
                        _run_pytest_shard(
                            f"{prefix}-multidev",
                            multi_dev_files,
                            multidev_env,
                            xml,
                            cache,
                            extra_pytest_args,
                        )
                    )
                return outcomes

            if len(single_die_files) >= 2 and not npu_disabled:
                logger.warning(
                    "python_executor_test running %s lane serially (files=%d, selected_dies=%s, probed=%s)",
                    prefix,
                    len(files_to_run),
                    selected_dies,
                    {k: (v.is_idle, v.free_hbm_mb) for k, v in (probed_dies_cache or {}).items()},
                )
            serial_env = dict(npu_env)
            if persistent_triton_root is not None:
                serial_env.setdefault(
                    "TRITON_CACHE_DIR",
                    _worker_triton_cache_dir(persistent_triton_root, tmp_dir, prefix, "0"),
                )
            xml = tmp_dir / f"{prefix}_serial.xml"
            cache = tmp_dir / f"cache_{prefix}_serial"
            outcomes.append(_run_pytest_shard(prefix, files_to_run, serial_env, xml, cache, extra_pytest_args))
            return outcomes

        # Run CPU shards and initial hard-NPU lane concurrently.
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(cpu_plans) + 1) as executor:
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
                    item_shards=item_spec or None,
                )
                for idx, (shard, item_spec) in enumerate(cpu_plans)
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

    cpu_max_wall = max((o.elapsed for o in cpu_outcomes), default=0.0)
    npu_max_wall = max((o.elapsed for o in npu_outcomes), default=0.0)
    logger.info(
        "python_executor_test finished in %.2fs "
        "(cpu_clean_tests=%d, cpu_max=%.1fs, npu_tests=%d, npu_skipped=%d, npu_max=%.1fs, promoted=%d)",
        total_wall,
        cpu_verified_tests,
        cpu_max_wall,
        npu_tests,
        npu_skipped,
        npu_max_wall,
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
