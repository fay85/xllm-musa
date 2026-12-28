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
if matches V2_BUGFIXES; then
  mode=v2_bugfixes
elif matches REASONING_PARSER; then
  mode=reasoning_parser
elif matches TOKENIZATION; then
  mode=tokenization
elif matches SERVICE4; then
  mode=service4
elif matches PROMPT; then
  mode=prompt
elif matches TOOL_TAIL; then
  mode=tool_tail
elif matches PREVIOUS; then
  mode=previous
elif matches BASE; then
  mode=base
elif matches DONOR; then
  mode=donor
else
  echo "Source files differ from the pinned base and donor. Nothing changed." >&2
  exit 1
fi
apply_previous() {
  if [[ "$mode" == previous ]]; then
    patch -s -F 0 -p1 --forward --batch "$@" < "$pkg/gateway-tool-tail.patch"
    return
  fi
  local prefix=""
  if [[ "$mode" == donor ]]; then prefix=donor-; fi
  patch -s -F 0 -p1 --forward --batch "$@" < "$pkg/""$prefix"service.patch
  patch -s -F 0 -p1 --forward --batch "$@" -d third_party/xllm < "$pkg/""$prefix"xllm.patch
  if [[ "$mode" == base ]]; then
    patch -s -F 0 -p1 --forward --batch "$@" -d third_party/minja < "$pkg/minja.patch"
  fi
  patch -s -F 0 -p1 --forward --batch "$@" < "$pkg/gateway-tool-tail.patch"
}
if [[ "$mode" != tool_tail && "$mode" != prompt && "$mode" != service4 && "$mode" != diagnostics && "$mode" != tokenization && "$mode" != reasoning_parser && "$mode" != v2_bugfixes ]]; then
  apply_previous --dry-run
  apply_previous
  sha256sum --quiet -c "$pkg/TOOL_TAIL.sha256"
fi
apply_set() {
  patch -s -F 0 -p1 --forward --batch "$@" < "$pkg/qwen4-prompt.patch"
}
if [[ "$mode" != prompt && "$mode" != service4 && "$mode" != diagnostics && "$mode" != tokenization && "$mode" != reasoning_parser && "$mode" != v2_bugfixes ]]; then
  apply_set --dry-run
  apply_set
  sha256sum --quiet -c "$pkg/PROMPT.sha256"
fi
apply_guard() {
  patch -s -F 0 -p1 --forward --batch "$@" < "$pkg/qwen4-tool-guard.patch"
}
if [[ "$mode" != service4 && "$mode" != diagnostics && "$mode" != tokenization && "$mode" != reasoning_parser && "$mode" != v2_bugfixes ]]; then
  apply_guard --dry-run
  apply_guard
  sha256sum --quiet -c "$pkg/SERVICE4.sha256"
fi
apply_diagnostics() {
  patch -s -F 0 -p1 --forward --batch "$@" < "$pkg/qwen4-tool-diagnostics.patch"
}
if [[ "$mode" != diagnostics && "$mode" != tokenization && "$mode" != reasoning_parser && "$mode" != v2_bugfixes ]]; then
  apply_diagnostics --dry-run
  apply_diagnostics
  sha256sum --quiet -c "$pkg/DIAGNOSTICS.sha256"
fi
apply_tokenization() {
  patch -s -F 0 -p1 --forward --batch "$@" < "$pkg/qwen4-tokenization.patch"
}
if [[ "$mode" != tokenization && "$mode" != reasoning_parser && "$mode" != v2_bugfixes ]]; then
  apply_tokenization --dry-run
  apply_tokenization
  sha256sum --quiet -c "$pkg/TOKENIZATION.sha256"
fi
apply_reasoning_parser() {
  patch -s -F 0 -p1 --forward --batch "$@" < "$pkg/qwen4-reasoning-parser.patch"
}
if [[ "$mode" != reasoning_parser && "$mode" != v2_bugfixes ]]; then
  apply_reasoning_parser --dry-run
  apply_reasoning_parser
  sha256sum --quiet -c "$pkg/REASONING_PARSER.sha256"
fi
apply_v2_bugfixes() {
  patch -s -F 0 -p1 --forward --batch "$@" < "$pkg/qwen4-v2-bugfixes.patch"
}
if [[ "$mode" != v2_bugfixes ]]; then
  apply_v2_bugfixes --dry-run
  apply_v2_bugfixes
  sha256sum --quiet -c "$pkg/V2_BUGFIXES.sha256"
fi
apply_v3_fixes() {
  patch -s -F 0 -p1 --forward --batch "$@" < "$pkg/qwen4-v3-fixes.patch"
}
apply_v3_fixes --dry-run
apply_v3_fixes
sha256sum --quiet -c "$pkg/PATCHED.sha256"
echo "Verified $mode -> patched sources."
