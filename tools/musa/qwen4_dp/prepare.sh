#!/usr/bin/env bash
set -euo pipefail
pkg=$(cd "$(dirname "$0")" && pwd -P)
cd "$pkg/../../.."
apply_once() {
  local root=$1 patch_file=$2
  (cd "$root"
   if patch -R -s -F0 -p1 --dry-run --batch --forward < "$patch_file" >/dev/null 2>&1; then return; fi
   patch -s -F0 -p1 --dry-run --batch --forward < "$patch_file"
   patch -s -F0 -p1 --batch --forward < "$patch_file")
}
if ! (cd third_party/Mooncake && sha256sum -c --quiet "$pkg/mooncake.sha256" >/dev/null 2>&1); then
  if (cd third_party/Mooncake && sha256sum -c --quiet "$pkg/mooncake-v2.sha256" >/dev/null 2>&1); then
    # Upgrade an existing row-copy checkout back to the batch-only transport.
    (cd third_party/Mooncake
     patch -s -R -F0 -p1 --dry-run --batch < "$pkg/mooncake-v1-to-v2.patch"
     patch -s -R -F0 -p1 --batch < "$pkg/mooncake-v1-to-v2.patch")
  else
    apply_once third_party/Mooncake "$pkg/mooncake-mtlink.patch"
  fi
  (cd third_party/Mooncake && sha256sum -c --quiet "$pkg/mooncake.sha256")
fi
# Reuse a verified local sort implementation or add the same filter as Service.
h=third_party/minja/include/minja/minja.hpp
case "$(sha256sum "$h" | cut -d' ' -f1)" in
  ab9bb305bf458774a05dad965ff7ab312ae0e6c3bd41794bdea45eca0cf6e519) apply_once third_party/minja "$pkg/service/minja.patch";;
  dca0ad16212a0a94d747e2a718df900b52c37be49b6b4ea7c21fd64675a2af4b) ;;
  *) echo 'Unknown minja version' >&2; exit 1;;
esac
