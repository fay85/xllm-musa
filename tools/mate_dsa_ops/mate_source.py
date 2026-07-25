"""Resolve and record the Mate source used by xLLM AOT builders."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_MATE_ROOT = Path(
    "/data/nfs_shared/jiaming.wang/test/workspace_ds/mate"
)


def configure_mate_source(mate_root: Path | None = None) -> dict[str, Any]:
    """Put the requested Mate checkout first on sys.path and return provenance."""

    root = Path(
        mate_root
        or os.environ.get("MATE_ROOT", str(DEFAULT_MATE_ROOT))
    ).expanduser().resolve()
    if not (root / "mate" / "__init__.py").is_file():
        raise FileNotFoundError(
            f"Mate source tree not found under {root}; "
            "pass --mate-root or set MATE_ROOT"
        )

    root_text = str(root)
    sys.path = [root_text] + [entry for entry in sys.path if entry != root_text]
    os.environ["MATE_ROOT"] = root_text

    def git(*args: str, default: str) -> str:
        try:
            return subprocess.check_output(
                ["git", "-C", str(root), *args],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return default

    return {
        "mate_source_root": root_text,
        "mate_git_commit": git("rev-parse", "HEAD", default="unknown"),
        "mate_git_dirty": bool(git("status", "--porcelain", default="unknown")),
    }
