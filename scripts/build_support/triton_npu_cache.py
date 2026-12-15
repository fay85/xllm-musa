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

"""Content-addressed cross-build cache for Ascend Triton NPU kernel binaries.

``third_party/torch_npu_ops/triton_npu/setup.py`` already validates a
``.cache_fingerprint`` inside ``TRITON_BINARY_PATH`` and skips kernel
regeneration when up to date.  However, the default output path lives inside
``build/``, so clean builds (``rm -rf build`` / ``git clean`` / fresh worktrees)
always miss and spend ~2.5-3 minutes regenerating all Triton NPU binaries.

This helper persists validated ``.npubin``/``.json``/``.cache_fingerprint``
bundles under a content-addressed directory (priority:
``XLLM_TRITON_NPU_CACHE_DIR`` > ``$XDG_CACHE_HOME/xllm/triton_npu`` >
``$XLLM_CACHE_ROOT/triton_npu`` > ``~/.cache/xllm/triton_npu``; disable with
``0``/``off``/``false``).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path

from scripts.build_support.utils import get_ascend_platform
from scripts.logger import logger

CACHE_SCHEMA_VERSION = 1
_BUNDLE_META_FILE = "bundle_meta.json"
_TRITON_FP_FILE = ".cache_fingerprint"
_KEY_STAMP_FILE = ".xllm_triton_cache_key"
_DEFAULT_MAX_ENTRIES = 8
_DISABLE_VALUES = frozenset({"", "0", "false", "no", "none", "off"})


def resolve_triton_npu_cache_dir(env: Mapping[str, str] | None = None) -> Path | None:
    """Resolve the persistent Triton NPU binary cache root, or ``None`` if disabled."""
    environ = os.environ if env is None else env
    raw = environ.get("XLLM_TRITON_NPU_CACHE_DIR")
    if raw is not None:
        val = raw.strip()
        if val.lower() in _DISABLE_VALUES:
            return None
        return Path(os.path.expanduser(val)).resolve()

    xdg = environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return (Path(os.path.expanduser(xdg)) / "xllm" / "triton_npu").resolve()

    ci_cache = environ.get("XLLM_CACHE_ROOT", "").strip()
    if ci_cache:
        return (Path(os.path.expanduser(ci_cache)) / "triton_npu").resolve()

    return (Path.home() / ".cache" / "xllm" / "triton_npu").resolve()


def _max_cache_entries(env: Mapping[str, str] | None = None) -> int:
    environ = os.environ if env is None else env
    raw = environ.get("XLLM_TRITON_NPU_MAX_ENTRIES", "").strip()
    if not raw:
        return _DEFAULT_MAX_ENTRIES
    try:
        return max(1, int(raw))
    except ValueError:
        return _DEFAULT_MAX_ENTRIES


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


def compute_triton_npu_cache_key(
    base_dir: str | Path,
    env: Mapping[str, str] | None = None,
    *,
    ascend_platform: str | None = None,
) -> str | None:
    """Compute a SHA-256 key over Triton NPU kernel sources and toolchain metadata."""
    environ = os.environ if env is None else env
    triton_root = Path(base_dir) / "third_party" / "torch_npu_ops" / "triton_npu"
    setup_py = triton_root / "setup.py"
    src_dir = triton_root / "triton_src"
    if not setup_py.is_file() or not src_dir.is_dir():
        return None

    plat = ascend_platform
    if plat is None:
        try:
            plat = get_ascend_platform()
        except Exception as exc:
            logger.warning(f"Skipping Triton NPU cache: unable to detect Ascend platform ({exc})")
            return None

    hasher = hashlib.sha256()
    header = (
        f"schema={CACHE_SCHEMA_VERSION}\n"
        f"platform={plat}\n"
        f"arch={platform.machine()}\n"
        f"python={platform.python_version()}\n"
        f"torch={_dist_version('torch')}\n"
        f"torch_npu={_dist_version('torch-npu', 'torch_npu')}\n"
        f"triton={_dist_version('triton-ascend', 'triton')}\n"
        f"ascend={_ascend_toolchain_sig(environ)}\n"
    )
    hasher.update(header.encode("utf-8"))

    # Hash every Python file under triton_npu (setup.py, top-level test_*.py,
    # and triton_src/**/*.py) so edits to any generator test invalidate cleanly.
    source_files = sorted(
        (
            p
            for p in triton_root.rglob("*.py")
            if p.is_file() and not ({"__pycache__", "binary"} & set(p.relative_to(triton_root).parts))
        ),
        key=lambda p: p.relative_to(triton_root).as_posix(),
    )
    for src_file in source_files:
        rel = src_file.relative_to(triton_root).as_posix()
        hasher.update(f"file={rel}\n".encode())
        hasher.update(src_file.read_bytes())
        hasher.update(b"\0")

    return hasher.hexdigest()


def _triton_binary_dir(cmake_dir: str | Path) -> Path:
    return Path(cmake_dir) / "third_party" / "torch_npu_ops" / "triton_npu" / "binary"


def _is_cached_asset_name(name: str) -> bool:
    return name == _TRITON_FP_FILE or name.endswith((".npubin", ".json"))


def _validate_cached_bundle(entry_dir: Path) -> dict[str, int] | None:
    meta_path = entry_dir / _BUNDLE_META_FILE
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(meta, dict) or meta.get("schema_version") != CACHE_SCHEMA_VERSION:
        return None
    file_sizes = meta.get("file_sizes")
    if not isinstance(file_sizes, dict) or not file_sizes:
        return None
    if _TRITON_FP_FILE not in file_sizes:
        return None

    npubin_count = 0
    validated: dict[str, int] = {}
    for name, expected_size in file_sizes.items():
        if not isinstance(name, str) or "/" in name or "\\" in name or name in (".", ".."):
            return None
        if not _is_cached_asset_name(name):
            return None
        if not isinstance(expected_size, int) or expected_size <= 0:
            return None
        candidate = entry_dir / name
        if not candidate.is_file() or candidate.is_symlink():
            return None
        try:
            actual_size = candidate.stat().st_size
        except OSError:
            return None
        if actual_size != expected_size:
            return None
        if name.endswith(".npubin"):
            npubin_count += 1
        validated[name] = expected_size

    if npubin_count == 0:
        return None
    return validated


def _copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.tmp.", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def try_restore_triton_npu_cache(
    base_dir: str | Path,
    cmake_dir: str | Path,
    device: str,
    env: Mapping[str, str] | None = None,
    *,
    ascend_platform: str | None = None,
) -> tuple[bool, str | None]:
    """Restore cached Triton NPU binaries before ``cmake --build`` runs.

    Returns ``(restored, cache_key)``.  When ``cache_key`` is non-None, the
    caller should invoke :func:`save_triton_npu_cache` after ``cmake --build``.
    """
    if device != "npu":
        return False, None
    environ = os.environ if env is None else env
    if environ.get("TRITON_BINARY_PATH", "").strip():
        return False, None

    cache_root = resolve_triton_npu_cache_dir(environ)
    if cache_root is None:
        return False, None

    cache_key = compute_triton_npu_cache_key(base_dir, environ, ascend_platform=ascend_platform)
    if cache_key is None:
        return False, None

    bin_dir = _triton_binary_dir(cmake_dir)
    key_stamp = bin_dir / _KEY_STAMP_FILE
    fp_file = bin_dir / _TRITON_FP_FILE
    if (
        key_stamp.is_file()
        and fp_file.is_file()
        and key_stamp.read_text(encoding="utf-8", errors="replace").strip() == cache_key
        and any(p.is_file() and p.stat().st_size > 0 for p in bin_dir.glob("*.npubin"))
    ):
        return True, cache_key

    entry_dir = cache_root / cache_key
    file_sizes = _validate_cached_bundle(entry_dir)
    if file_sizes is None:
        return False, cache_key

    try:
        bin_dir.mkdir(parents=True, exist_ok=True)
        # Prune stale assets before restoring so old and new binaries never mix.
        for existing in list(bin_dir.iterdir()):
            if existing.is_file() and (_is_cached_asset_name(existing.name) or existing.name == _KEY_STAMP_FILE):
                if existing.name not in file_sizes:
                    existing.unlink(missing_ok=True)

        # Copy binaries/JSON first, then .cache_fingerprint last so partial
        # restores never look valid to triton_npu/setup.py.
        for name in sorted(n for n in file_sizes if n != _TRITON_FP_FILE):
            _copy_file_atomic(entry_dir / name, bin_dir / name)
        _copy_file_atomic(entry_dir / _TRITON_FP_FILE, bin_dir / _TRITON_FP_FILE)
        (bin_dir / _KEY_STAMP_FILE).write_text(cache_key + "\n", encoding="utf-8")
        try:
            os.utime(entry_dir, None)
        except OSError:
            pass
    except OSError as exc:
        logger.warning(f"Failed to restore Triton NPU cache entry {cache_key[:12]}: {exc}")
        return False, cache_key

    npubin_count = sum(1 for n in file_sizes if n.endswith(".npubin"))
    logger.info(f"Restored {npubin_count} Triton NPU kernel binary(ies) from cache ({cache_key[:12]})")
    return True, cache_key


def _prune_old_entries(cache_root: Path, keep_key: str, max_entries: int) -> None:
    try:
        candidates: list[tuple[float, Path]] = []
        for entry in cache_root.iterdir():
            if not entry.is_dir() or entry.name.startswith(".") or entry.name == keep_key:
                continue
            if not (entry / _BUNDLE_META_FILE).is_file():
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
            stale_tmp = cache_root / f".prune-{victim.name}-{os.getpid()}-{time.time_ns()}"
            try:
                os.rename(victim, stale_tmp)
                shutil.rmtree(stale_tmp, ignore_errors=True)
            except OSError:
                shutil.rmtree(victim, ignore_errors=True)
    except OSError:
        pass


def save_triton_npu_cache(
    cmake_dir: str | Path,
    cache_key: str,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Persist built Triton NPU binaries atomically under ``<cache_root>/<cache_key>``."""
    environ = os.environ if env is None else env
    cache_root = resolve_triton_npu_cache_dir(environ)
    if cache_root is None:
        return False

    bin_dir = _triton_binary_dir(cmake_dir)
    fp_file = bin_dir / _TRITON_FP_FILE
    if not bin_dir.is_dir() or not fp_file.is_file():
        return False

    assets: list[Path] = []
    npubin_count = 0
    for item in sorted(bin_dir.iterdir()):
        if not item.is_file() or item.is_symlink() or not _is_cached_asset_name(item.name):
            continue
        try:
            size = item.stat().st_size
        except OSError:
            return False
        if size <= 0:
            return False
        if item.name.endswith(".npubin"):
            npubin_count += 1
        assets.append(item)

    if npubin_count == 0:
        return False

    entry_dir = cache_root / cache_key
    if _validate_cached_bundle(entry_dir) is not None:
        try:
            (bin_dir / _KEY_STAMP_FILE).write_text(cache_key + "\n", encoding="utf-8")
            os.utime(entry_dir, None)
        except OSError:
            pass
        return True

    stage_dir: Path | None = None
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
        stage_dir = Path(tempfile.mkdtemp(prefix=f".stage-{cache_key[:12]}-", dir=str(cache_root)))
        file_sizes: dict[str, int] = {}
        for src in assets:
            dst = stage_dir / src.name
            shutil.copy2(src, dst)
            file_sizes[src.name] = dst.stat().st_size

        meta = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_key": cache_key,
            "file_sizes": file_sizes,
        }
        (stage_dir / _BUNDLE_META_FILE).write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

        try:
            os.rename(stage_dir, entry_dir)
            stage_dir = None
        except OSError:
            # Recover from an incomplete/corrupt existing directory (e.g. after a crash).
            if entry_dir.exists() and _validate_cached_bundle(entry_dir) is None:
                stale = cache_root / f".stale-{cache_key[:12]}-{os.getpid()}-{time.time_ns()}"
                os.rename(entry_dir, stale)
                shutil.rmtree(stale, ignore_errors=True)
                os.rename(stage_dir, entry_dir)
                stage_dir = None
            elif _validate_cached_bundle(entry_dir) is not None:
                # A concurrent builder already published a valid bundle.
                pass
            else:
                raise

        try:
            (bin_dir / _KEY_STAMP_FILE).write_text(cache_key + "\n", encoding="utf-8")
        except OSError:
            pass

        _prune_old_entries(cache_root, cache_key, _max_cache_entries(environ))
        logger.info(f"Saved {npubin_count} Triton NPU kernel binary(ies) to cache ({cache_key[:12]})")
        return True
    except OSError as exc:
        logger.warning(f"Failed to save Triton NPU cache entry {cache_key[:12]}: {exc}")
        return False
    finally:
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
