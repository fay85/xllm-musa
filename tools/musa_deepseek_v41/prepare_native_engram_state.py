#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Standalone exporter for tokenizer-derived DeepSeek-V4.1 native Engram metadata.

Zero internal xllm.python imports; works both inside the repository and installed
under /opt/xllm/bin/prepare_native_engram_state.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
from typing import Any, Callable, Sequence
import unicodedata

import numpy as np

_WHITESPACE_RE = re.compile(r"\s+")
_SENTINEL = "\ue000"


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 2**32 (same witnesses as vLLM/xLLM)."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    r = 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 7, 61):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _find_next_prime(start: int, seen_primes: set[int]) -> int:
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def _build_layout(cfg: dict[str, Any]) -> tuple[tuple[int, ...], np.ndarray, np.ndarray, int]:
    layer_ids = tuple(int(i) for i in cfg["engram_layer_ids"])
    num_embeddings = tuple(int(n) for n in cfg["engram_num_embeddings"])
    max_ngram_size = int(cfg["engram_max_ngram_size"])
    n_heads = int(cfg["engram_n_heads"])
    engram_vocab_size = int(cfg["engram_vocab_size"])
    if len(layer_ids) != len(num_embeddings):
        raise ValueError("engram_layer_ids and engram_num_embeddings length mismatch")
    if max_ngram_size < 2:
        raise ValueError(f"engram_max_ngram_size must be >= 2, got {max_ngram_size}")

    primes: list[list[list[int]]] = []
    seen: set[int] = set()
    for _ in layer_ids:
        per_ngram = []
        for _ in range(max_ngram_size - 1):
            sizes = []
            current = engram_vocab_size - 1
            for _ in range(n_heads):
                current = _find_next_prime(current, seen)
                seen.add(current)
                sizes.append(current)
            per_ngram.append(sizes)
        primes.append(per_ngram)

    offsets = []
    for layer_idx, layer_primes in enumerate(primes):
        flat = [size for per_ngram in layer_primes for size in per_ngram]
        if sum(flat) > num_embeddings[layer_idx]:
            raise ValueError(
                f"engram layer {layer_ids[layer_idx]} prime buckets exceed engram_num_embeddings"
            )
        prefix = [0]
        for size in flat[:-1]:
            prefix.append(prefix[-1] + size)
        offsets.append(prefix)

    return (
        layer_ids,
        np.asarray(primes, dtype=np.int64),
        np.asarray(offsets, dtype=np.int64),
        (max_ngram_size - 1) * n_heads,
    )


def _compute_hash_multipliers(
    layer_ids: Sequence[int], max_ngram_size: int, compressed_vocab_size: int
) -> np.ndarray:
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // compressed_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * int(layer_id))
        values = generator.integers(
            low=0, high=multiplier_bound, size=(max_ngram_size,), dtype=np.int64
        )
        rows.append(values * 2 + 1)
    return np.stack(rows, axis=0).astype(np.int64, copy=False)


def _make_normalizer() -> Callable[[str], str]:
    """Use HuggingFace tokenizers Rust normalizer (matches training bit-for-bit)."""
    from tokenizers import Regex, normalizers

    norm = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), _SENTINEL),
            normalizers.Strip(),
            normalizers.Replace(_SENTINEL, " "),
        ]
    )
    return norm.normalize_str


def _build_compressed_token_map(
    token_texts: Sequence[str], id_to_token: Callable[[int], str] | None = None
) -> tuple[np.ndarray, int]:
    normalize_fn = _make_normalizer()
    key_to_new: dict[str, int] = {}
    lookup: list[int] = []
    for token_id, text in enumerate(token_texts):
        if "\ufffd" in text:
            key = id_to_token(token_id) if id_to_token is not None else text
        else:
            normalized = normalize_fn(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup.append(new_id)
    return np.asarray(lookup, dtype=np.int64), len(key_to_new)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _existing_matches(output: Path, cfg_sha: str, tok_sha: str) -> bool:
    if not output.is_file() or output.stat().st_size < 16:
        return False
    try:
        with output.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(hdr_len).decode("utf-8"))
        meta = header.get("__metadata__", {})
        return (
            meta.get("config_sha256") == cfg_sha
            and meta.get("tokenizer_sha256") == tok_sha
        )
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-view", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default="auto")
    parser.add_argument(
        "--if-missing",
        action="store_true",
        help="Reuse existing output when config/tokenizer sha256 match.",
    )
    args = parser.parse_args()
    if args.output.name != "engram_hash_state.native" and not args.output.name.endswith(".native"):
        raise ValueError("Use .native suffix to keep this sidecar outside weight discovery")

    model = args.model_view
    cfg_path = model / "config.json"
    tok_path = model / "tokenizer.json"
    cfg_sha = _sha(cfg_path)
    tok_sha = _sha(tok_path)
    if args.if_missing and _existing_matches(args.output, cfg_sha, tok_sha):
        return

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = raw.get("text_config", raw)
    vocab_size = int(cfg["vocab_size"])
    compressed_vocab_size = int(cfg["engram_compressed_vocab_size"])
    max_ngram_size = int(cfg["engram_max_ngram_size"])
    layer_ids, primes, offsets, n_hash_cols = _build_layout(cfg)
    expected = _compute_hash_multipliers(layer_ids, max_ngram_size, compressed_vocab_size)

    source = model / "engram_hash_state.bin"
    if source.is_file():
        import torch

        state = torch.load(source, map_location="cpu", weights_only=True)
        token_map = state["token_map"].to(torch.int64).cpu().numpy()
        multipliers = state["multipliers"].to(torch.int64).cpu().numpy()
        source_sha = _sha(source)
        if not np.array_equal(multipliers, expected):
            raise ValueError("Hash multipliers differ from the configured reference algorithm")
    else:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(tok_path))
        tok_vocab = tokenizer.get_vocab_size(with_added_tokens=True)
        if tok_vocab != vocab_size:
            raise ValueError(
                f"Tokenizer vocab size ({tok_vocab}) != config vocab_size ({vocab_size})"
            )
        token_texts = tokenizer.decode_batch(
            [[token_id] for token_id in range(vocab_size)],
            skip_special_tokens=False,
        )
        token_map, compressed = _build_compressed_token_map(
            token_texts, id_to_token=tokenizer.id_to_token
        )
        if compressed != compressed_vocab_size:
            raise ValueError(
                f"Compressed vocab mismatch: got {compressed}, expected {compressed_vocab_size}"
            )
        multipliers = expected
        source_sha = "computed_from_tokenizer"

    if token_map.ndim != 1 or token_map.size != vocab_size:
        raise ValueError("Tokenizer-derived map does not cover the frozen vocabulary")
    if int(token_map.max()) + 1 != compressed_vocab_size or int(token_map.min()) < 0:
        raise ValueError("Tokenizer map does not match the configured compressed vocabulary")

    values = {
        "token_map": token_map,
        "multipliers": multipliers,
        "primes": primes,
        "offsets": offsets,
        "layer_ids": np.asarray(layer_ids, dtype=np.int64),
    }
    metadata = {
        "model_revision": args.revision,
        "config_sha256": cfg_sha,
        "source_engram_state_sha256": source_sha,
        "tokenizer_sha256": tok_sha,
        "scope": "tokenizer-derived metadata only; no original weights modified",
    }
    header: dict[str, Any] = {"__metadata__": metadata}
    payloads: list[bytes] = []
    offset = 0
    for name, arr in values.items():
        payload = np.ascontiguousarray(arr, dtype="<i8").tobytes()
        header[name] = {
            "dtype": "I64",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
        payloads.append(payload)

    head = json.dumps(header, separators=(",", ":")).encode("utf-8")
    head += b" " * ((-len(head)) % 8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    with tmp_path.open("wb") as file:
        file.write(struct.pack("<Q", len(head)))
        file.write(head)
        for payload in payloads:
            file.write(payload)
    os.replace(tmp_path, args.output)

    report = {
        **metadata,
        "path": str(args.output),
        "sha256": _sha(args.output),
        "bytes": args.output.stat().st_size,
        "layers": list(layer_ids),
        "columns_per_layer": n_hash_cols,
        "token_map_entries": int(token_map.size),
    }
    if not args.if_missing:
        args.output.with_suffix(".manifest.json").write_text(json.dumps(report, indent=2))
    print(f"Prepared native Engram metadata: {args.output} ({report['bytes']} bytes)")


if __name__ == "__main__":
    main()
