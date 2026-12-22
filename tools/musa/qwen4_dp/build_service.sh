#!/usr/bin/env bash
# Rebuild the router and coordinator using only the installed SDK dependencies.
set -euo pipefail
pkg=$(cd "$(dirname "$0")" && pwd -P)/service
dest=$(realpath "$pkg/../../../..")/build/musa4310
stage=$dest/service
mkdir -p "$stage"
cd "$stage"
mkdir -p tmp cache
export TMPDIR="$stage/tmp" HOME="$stage/cache"
if [[ ! -d src ]]; then cp -a --reflink=auto /workspace/xllm-service-issue3 src; fi
if [[ ! -d build ]]; then cp -a --reflink=auto /workspace/xllm-service-issue3-build build; fi
bash "$pkg/apply.sh" "$stage/src"
python3 "$pkg/build_service.py"
ninja -C out -j"${JOBS:-8}" -f service-only.ninja xllm_service/xllm_master_serving tests/check_service
export QWEN4_CHAT_TEMPLATE=/mnt/nfs_shared/models/Qwen4-35B-A3B-FP8/chat_template.jinja
bash "$pkg/check.sh" focused
install -m 755 out/xllm_service/xllm_master_serving "$dest/xllm_master_serving.next"
mv "$dest/xllm_master_serving.next" "$dest/xllm_master_serving"
