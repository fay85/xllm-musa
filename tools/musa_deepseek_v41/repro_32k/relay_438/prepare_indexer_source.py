# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the exact causal-indexer builder source in a separate directory."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


PACKAGE = Path(__file__).resolve().parent
BINDING = json.loads((PACKAGE / "indexer-binding.json").read_text())


def check(path: Path, expected: str) -> None:
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}: {actual}")


def prepare(repository: Path, output: Path) -> None:
    script = Path(BINDING["source_path"])
    patch = PACKAGE / "indexer_causal16.patch"
    check(patch, BINDING["patch_sha256"])
    check(repository / script, BINDING["base_source_sha256"])
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix="v41-indexer-", dir=output.parent) as temporary:
        stage = Path(temporary) / "source"
        (stage / script.parent).mkdir(parents=True)
        shutil.copyfile(repository / script, stage / script)
        (stage / "scripts").mkdir()
        shutil.copyfile(repository / "scripts/logger.py", stage / "scripts/logger.py")
        subprocess.run(["git", "apply", str(patch)], cwd=stage, check=True)
        check(stage / script, BINDING["causal_extension_sha256"])
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.repo.resolve(), args.output.resolve())
    print(json.dumps({"script": str(args.output / BINDING["source_path"]),
                      "source_sha256": BINDING["causal_extension_sha256"],
                      "expected_outputs": BINDING["runtime_expected_files_sha256"]}))


if __name__ == "__main__":
    main()
