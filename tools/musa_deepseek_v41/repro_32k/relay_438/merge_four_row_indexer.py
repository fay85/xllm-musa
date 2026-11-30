# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Merge the measured original Indexer provider and its four-row extension."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

PACKAGE = Path(__file__).resolve().parent
SYMBOL = "indexer_score_four_rows"


def digest(path):
    with path.open("rb") as source:
        value = sha256()
        for block in iter(lambda: source.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def read_manifest(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected provider manifest at {path}")
    return json.loads(path.read_text())


def merge(original, extension, output, binding):
    base = read_manifest(original / "manifest.json", binding["provider_base_manifest_sha256"])
    new = read_manifest(extension / "manifest.json", binding["generated_four_row_manifest_sha256"])
    if base["target"] != new["target"] or set(new["kernels"]) != {SYMBOL} or SYMBOL in base["kernels"]:
        raise ValueError("Expected an extension for the same target with exactly one new symbol")
    sources = [(original, entry) for entry in base["kernels"].values()]
    sources.append((extension, new["kernels"][SYMBOL]))
    manifest = {**base, "kernels": base["kernels"] | new["kernels"]}
    expected = binding["combined_provider_sha256"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)

    with TemporaryDirectory(prefix=".indexer-four-row-", dir=output.parent) as temporary:
        staged = Path(temporary) / "provider"
        staged.mkdir()
        seen = set()
        for directory, entry in sources:
            name = entry["file"]
            if name in seen or name == "manifest.json" or Path(name).name != name:
                raise ValueError(f"Invalid or duplicate Indexer payload {name}")
            seen.add(name)
            binary = directory / name
            if digest(binary) != entry["sha256"]:
                raise ValueError(f"Unexpected payload SHA-256 for {binary}")
            copyfile(binary, staged / name)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        actual = {p.name: digest(p) for p in staged.iterdir()}
        if actual != expected:
            raise ValueError("Merged provider differs from the full measured provider")
        staged.rename(output)
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="Complete 19-kernel original provider")
    parser.add_argument("extension", type=Path, help="Output of build_indexer_four_rows_aot.py")
    parser.add_argument("output", type=Path, help="New directory for the merged provider")
    args = parser.parse_args()
    binding = json.loads((PACKAGE / "four_row_indexer_binding.json").read_text())
    result = merge(args.original, args.extension, args.output, binding)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
