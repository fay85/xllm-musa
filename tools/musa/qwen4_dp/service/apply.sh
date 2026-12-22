#!/usr/bin/env bash
# Run on an isolated copy of the matching source, not a production checkout.
set -euo pipefail
pkg=$(cd "$(dirname "$0")" && pwd -P)
cd "$1"
if [[ -e "$pkg/SHA256SUMS" ]]; then
  (cd "$pkg" && sha256sum --quiet -c SHA256SUMS)
fi
matches() { sha256sum --quiet -c "$pkg/$1.sha256" >/dev/null 2>&1; }
if matches PATCHED; then
  echo "Already patched."
  exit 0
fi
if matches PREVIOUS; then
  mode=previous
elif matches BASE; then
  mode=base
elif matches DONOR; then
  mode=donor
else
  echo "Source files differ from the pinned base and donor. Nothing changed." >&2
  exit 1
fi
apply_set() {
  if [[ "$mode" == previous ]]; then
    patch -s -F 0 -p1 --forward --batch "$@" < "$pkg/gateway-tool-tail.patch"
    return
  fi
  local prefix=''
  if [[ "$mode" == donor ]]; then prefix=donor-; fi
  patch -s -F 0 -p1 --forward --batch "$@" < "$pkg/""$prefix"service.patch
  patch -s -F 0 -p1 --forward --batch "$@" -d third_party/xllm < "$pkg/""$prefix"xllm.patch
  if [[ "$mode" == base ]]; then
    patch -s -F 0 -p1 --forward --batch "$@" -d third_party/minja < "$pkg/minja.patch"
  fi
  patch -s -F 0 -p1 --forward --batch "$@" < "$pkg/gateway-tool-tail.patch"
}
apply_set --dry-run
apply_set
sha256sum --quiet -c "$pkg/PATCHED.sha256"
echo "Verified $mode -> patched sources."
