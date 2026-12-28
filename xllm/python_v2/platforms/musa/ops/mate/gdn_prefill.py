# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MATE GDN synchronization compatibility shared by AOT and JIT builds."""

from __future__ import annotations

import hashlib
import linecache
import re
import types
from functools import lru_cache
from pathlib import Path
from typing import Any

from scripts.logger import logger

_GDN_PREFILL_SYNC_STMT = "T.sync_threads(3, 128)"
_GDN_PREFILL_WS0_SYNC_RE = re.compile(r"^T\.sync_threads\(\s*\d+\s*,\s*128\s*\)$")
_GDN_PREFILL_RAW_PATTERN = re.compile(
    r"^(?P<indent>[ \t]*)T\.gemm\(\s*pa_shared\[i_s % 2,\s*:\s*,\s*:\s*\],\s*v_shared,\s*uv_fragment\b",
    re.MULTILINE,
)
_GDN_PREFILL_WAR_PATTERN = re.compile(
    r"^(?P<indent>[ \t]*)for\s+j_s\s*,\s*j_v\s+in\s+T\.Parallel\(\s*block_S\s*,\s*DV\s*\)\s*:\s*\n"
    r"[ \t]*v_shared\[\s*j_s\s*,\s*perm_dv\(\s*j_v\s*\)\s*\]\s*=\s*uv_fragment\[\s*j_s\s*,\s*j_v\s*\]",
    re.MULTILINE,
)
_GDN_PREFILL_SYMBOL = '"tilelang_fused_chunk_gdn_prefill_kernel"'
_GDN_PREFILL_PATCHED_SYMBOL = '"xllm_synced_v3_tilelang_fused_chunk_gdn_prefill_kernel"'


def _prev_code_line(source: str, match_start: int) -> str | None:
    """Return the immediately preceding non-empty executable line (comments stripped)."""
    for raw_line in reversed(source[:match_start].splitlines()):
        stripped = raw_line.split("#", 1)[0].strip()
        if stripped:
            return stripped
    return None


def _has_adjacent_sync(source: str, match_start: int, *, exact_stmt: str | None = None) -> bool:
    prev = _prev_code_line(source, match_start)
    if prev is None:
        return False
    if exact_stmt is not None:
        return prev == exact_stmt
    return _GDN_PREFILL_WS0_SYNC_RE.match(prev) is not None


def _inject_sync_before(
    source: str, pattern: re.Pattern[str], label: str, source_path: Path, digest: str
) -> tuple[str, bool]:
    matches = list(pattern.finditer(source))
    if len(matches) != 1:
        raise RuntimeError(
            f"Cannot locate unique {label} anchor in MATE GDN prefill kernel "
            f"(found={len(matches)}, path={source_path}, sha256={digest})"
        )
    match = matches[0]
    if _has_adjacent_sync(source, match.start()):
        return source, False
    indent = match.group("indent")
    patched = source[: match.start()] + f"{indent}{_GDN_PREFILL_SYNC_STMT}\n" + source[match.start() :]
    return patched, True


def _alternate_state_ready_barriers(source: str, source_path: Path, digest: str) -> str:
    # Under concurrent MUSA launches, the K @ H consumer can see the previous
    # state from chunk 2 onward. Match the Q/K pipeline's two barrier phases.
    # The state tile itself stays single-buffered and protected by h_is_free.
    replacements = (
        ("h_is_ready = T.alloc_barrier(arrive_count=512)", "h_is_ready = T.alloc_barrier(arrive_count=[512] * 2)", 1),
        ("T.barrier_wait(h_is_ready, i_s % 2)", "T.barrier_wait(h_is_ready[i_s % 2], consumer_phase(i_s))", 2),
        ("T.barrier_arrive(h_is_ready)", "T.barrier_arrive(h_is_ready[i_s % 2])", 1),
    )
    if all(source.count(new) == count and old not in source for old, new, count in replacements):
        return source
    for old, new, count in replacements:
        pattern = r"(?m)^([ \t]*)" + re.escape(old).replace(r"\ ", r"\s*") + r"(?=[ \t]*(?:#|$))"
        source, matched = re.subn(pattern, rf"\g<1>{new}", source)
        if matched != count or source.count(new) != count:
            raise RuntimeError(f"Unexpected MATE GDN state barrier {old!r} (path={source_path}, sha256={digest})")
    return source


@lru_cache(maxsize=1)
def synced_gdn_prefill_builder() -> Any:
    """Synchronize the Vd MMA and recurrent state handoff in MATE GDN prefill."""
    from mate.gdn_kernels.tilelang import gdn_prefill as mate_gdn_prefill

    source_path = Path(mate_gdn_prefill.__file__)
    source = source_path.read_text(encoding="utf-8")
    src_digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]

    patched, raw_patched = _inject_sync_before(
        source, _GDN_PREFILL_RAW_PATTERN, "ws(0) RAW v_shared->Vd MMA", source_path, src_digest
    )
    patched, war_patched = _inject_sync_before(
        patched, _GDN_PREFILL_WAR_PATTERN, "ws(0) WAR Vd MMA->v_shared", source_path, src_digest
    )
    patched = _alternate_state_ready_barriers(patched, source_path, src_digest)

    if patched == source:
        logger.info(
            "Using upstream MATE GDN prefill kernel with Vd and state barriers (path=%s, sha256=%s)",
            source_path,
            src_digest,
        )
        return mate_gdn_prefill.tilelang_fused_chunk_gdn_prefill

    if _GDN_PREFILL_SYMBOL not in patched:
        raise RuntimeError(
            f"Cannot rename patched MATE GDN prefill kernel symbol "
            f"(symbol={_GDN_PREFILL_SYMBOL}, path={source_path}, sha256={src_digest})"
        )
    patched = patched.replace(_GDN_PREFILL_SYMBOL, _GDN_PREFILL_PATCHED_SYMBOL, 1)

    # Self-verify both barriers (exact statement immediately before each anchor) and renamed symbol.
    for pattern, label in (
        (_GDN_PREFILL_RAW_PATTERN, "RAW"),
        (_GDN_PREFILL_WAR_PATTERN, "WAR"),
    ):
        verify_match = pattern.search(patched)
        if verify_match is None or not _has_adjacent_sync(
            patched, verify_match.start(), exact_stmt=_GDN_PREFILL_SYNC_STMT
        ):
            raise RuntimeError(
                f"Post-patch verification failed for {label} barrier in MATE GDN prefill kernel "
                f"(path={source_path}, sha256={src_digest})"
            )
    if _GDN_PREFILL_PATCHED_SYMBOL not in patched:
        raise RuntimeError(f"Post-patch verification failed for renamed kernel symbol (path={source_path})")

    patched_digest = hashlib.sha256(patched.encode("utf-8")).hexdigest()[:16]
    virtual_filename = f"<xllm_synced_gdn_prefill_{patched_digest}>"
    linecache.cache[virtual_filename] = (
        len(patched),
        None,
        patched.splitlines(keepends=True),
        virtual_filename,
    )
    module = types.ModuleType(f"_xllm_synced_gdn_prefill_{patched_digest}")
    module.__file__ = virtual_filename
    exec(compile(patched, virtual_filename, "exec", dont_inherit=True), module.__dict__)
    logger.info(
        "Using runtime-patched MATE GDN prefill kernel "
        "(raw_patched=%s, war_patched=%s, path=%s, src_sha256=%s, patched_sha256=%s)",
        raw_patched,
        war_patched,
        source_path,
        src_digest,
        patched_digest,
    )
    return module.tilelang_fused_chunk_gdn_prefill
