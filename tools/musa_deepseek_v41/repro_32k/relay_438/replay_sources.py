# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Restore the recorded 4.3.8 role sources without touching the checkout."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import tempfile

PACKAGE = Path(__file__).resolve().parent
MANIFEST = json.loads((PACKAGE / "source-replay.json").read_text())


def restore_sources(repo, variant, target):
    record = MANIFEST["variants"][variant]
    hashes = MANIFEST["common_source_sha256"] | record["variant_source_sha256"]
    if len(hashes) != record["source_count"]:
        raise ValueError("The build source manifest has inconsistent file counts")
    objects = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--path-format=absolute",
         "--git-path", "objects"], text=True
    ).strip()
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(prefix="xllm-guide438-git-") as scratch:
        subprocess.run(["git", "init", "--quiet", "--bare", scratch], check=True)
        env = dict(os.environ, GIT_ALTERNATE_OBJECT_DIRECTORIES=objects)
        git = ["git", "--git-dir", scratch]
        subprocess.run(git + ["read-tree", MANIFEST["measurement_source_base"]], env=env, check=True)
        for patch in record["patches"]:
            artifact = PACKAGE / patch["file"]
            if sha256(artifact.read_bytes()).hexdigest() != patch["sha256"]:
                raise ValueError(f"Unexpected patch SHA-256 for {artifact.name}")
            subprocess.run(git + ["apply", "--cached", str(artifact)], env=env, check=True)
        tree = subprocess.check_output(git + ["write-tree"], env=env, text=True).strip()
        if tree != record["source_tree"]:
            raise ValueError("The reconstructed Git tree differs from the recorded role tree")

        paths = [Path(name) for name in hashes]
        if any(path.is_absolute() or ".." in path.parts for path in paths):
            raise ValueError("A source entry is outside the reconstructed tree")
        request = "".join(f":{name}\n" for name in hashes).encode()
        response = subprocess.run(git + ["cat-file", "--batch"], env=env, input=request,
                                  stdout=subprocess.PIPE, check=True).stdout
        entries = BytesIO(response)
        with tempfile.TemporaryDirectory(prefix=f"{target.name}.", dir=target.parent) as staging:
            destination = Path(staging) / "sources"
            destination.mkdir()
            for name, expected in hashes.items():
                header = entries.readline().split()
                if len(header) != 3 or header[1] != b"blob":
                    raise ValueError(f"Missing recorded source {name}")
                content = entries.read(int(header[2]))
                if entries.read(1) != b"\n" or sha256(content).hexdigest() != expected:
                    raise ValueError(f"Source hash mismatch for {name}")
                file = destination / name
                file.parent.mkdir(exist_ok=True, parents=True)
                file.write_bytes(content)
            if entries.read(1):
                raise ValueError("Unexpected trailing Git data")
            if target.exists():
                raise FileExistsError(target)
            destination.rename(target)
    return {"variant": variant, "source_count": len(hashes), "source_tree": tree,
            "measured_ELF_sha256": record["measured_ELF_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Git checkout containing the recorded base")
    parser.add_argument("variant", choices=sorted(MANIFEST["variants"]))
    parser.add_argument("output", type=Path, help="New directory for verified build source files")
    args = parser.parse_args()
    print(json.dumps(restore_sources(args.repo.resolve(), args.variant, args.output.resolve())))


if __name__ == "__main__":
    main()
