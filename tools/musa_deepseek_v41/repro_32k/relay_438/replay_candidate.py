# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Restore or independently build an unmeasured 4.3.8 follow-up candidate."""

import argparse
import json
import mmap
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from rebuild_verified import WORKSPACE, build_from_archive, checked_hash
from replay_sources import MANIFEST, restore_sources

CANDIDATES = Path(__file__).resolve().parent / "candidates"
BINDINGS = json.loads((CANDIDATES / "bindings.json").read_text())


def candidate_hashes(binding):
    parent = MANIFEST["variants"][binding["parent_variant"]]
    hashes = MANIFEST["common_source_sha256"] | parent["variant_source_sha256"]
    for name, record in binding["source_overlay"].items():
        if hashes.get(name) != record["old_sha256"]:
            raise ValueError(f"Unexpected parent digest for {name}")
        hashes[name] = record["new_sha256"]
    return hashes


def verify_source(source, hashes):
    for name, digest in hashes.items():
        checked_hash(source / name, digest)


def restore_candidate(repo, target, binding, hashes):
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(prefix=f"{target.name}.", dir=target.parent) as scratch:
        source = Path(scratch) / "sources"
        restore_sources(repo, binding["parent_variant"], source)
        patches = []
        for name, digest in binding["patches"].items():
            path = CANDIDATES / name
            checked_hash(path, digest)
            patches.append(str(path))
        subprocess.run(["git", "apply", "--check", *patches], cwd=source, check=True)
        subprocess.run(["git", "apply", *patches], cwd=source, check=True)
        verify_source(source, hashes)
        if target.exists():
            raise FileExistsError(target)
        source.rename(target)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("candidate", choices=sorted(BINDINGS))
    commands = cli.add_subparsers(dest="mode", required=True)
    replay = commands.add_parser("sources")
    replay.add_argument("repo", type=Path)
    replay.add_argument("output", type=Path)
    for mode in ("dry-run", "build"):
        build = commands.add_parser(mode)
        build.add_argument("--compatibility-header", required=True, type=Path)
        build.add_argument("--output", required=True, type=Path)
        build.add_argument("--jobs", type=int, choices=range(1, 17), default=16)
    args = cli.parse_args()
    binding = BINDINGS[args.candidate]
    parent = MANIFEST["variants"][binding["parent_variant"]]
    hashes = candidate_hashes(binding)
    proof = {
        "candidate": args.candidate,
        "mode": args.mode,
        "parent_variant": binding["parent_variant"],
        "source_count": len(hashes),
        "source_overlay": binding["source_overlay"],
        "measured_ELF_sha256": parent["measured_ELF_sha256"],
    }
    args.output = args.output.resolve()
    if args.mode == "sources":
        restore_candidate(args.repo.resolve(), args.output, binding, hashes)
    else:
        args.source = WORKSPACE
        args.compatibility_header = args.compatibility_header.absolute()
        verify_source(args.source, hashes)
        build_from_archive(args, proof)
        if args.mode == "build":
            if not proof["compiled"] or proof["ELF_matches_measured"]:
                raise RuntimeError("Expected a newly compiled candidate ELF")
            with (args.output / "xllm").open("rb") as binary:
                with mmap.mmap(binary.fileno(), 0, access=mmap.ACCESS_READ) as data:
                    for marker in binding["elf_markers"]:
                        if data.find(marker.encode()) == -1:
                            raise RuntimeError(f"Candidate ELF lacks {marker}")
            (args.output / "candidate-elf-verified.json").write_text(
                json.dumps(proof, indent=2) + "\n"
            )
    print(json.dumps(proof))


if __name__ == "__main__":
    main()
