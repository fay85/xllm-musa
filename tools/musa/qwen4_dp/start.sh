#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$(realpath "$0")")"
mkdir -p /workspace/qwen4-state
exec 9>/workspace/qwen4-state/start.lock
flock -n 9
export TMPDIR=/workspace/qwen4-state PYTHONDONTWRITEBYTECODE=1
exec python3 -Bu "$PWD/serve.py"
