#!/usr/bin/env bash
# Call the original client from the unpacked POC 20k package.
set -euo pipefail
umask 077
base=${PORT_BASE:-25100}
dir=$(realpath -m "${1:?Pass a new results directory}")
mkdir -p "$dir"
case "${2:-c24}" in
  c24) levels=24; cursor=177;;
  sweep) levels=1,4,8,12,16,20,24,28,32; cursor=0;;
  *) echo 'Use c24 or sweep' >&2; exit 2;;
esac
out="$dir/${2:-c24}"
[[ ! -e ${out}_requests.jsonl && ! -e ${out}_summary.json ]]
export TMPDIR="$dir"
cd "${POC_ROOT:-/workspace/sweep1217/xllm_bench_poc20k_v1}"
echo '6eaf1172adadb9a7f19c893b885971563622cbc081859ac3fc163f1aaf391060  bench_unified.py'|sha256sum -c -
curl -fsS "http://127.0.0.1:$base/readyz" | grep -q '"ready"'
exec python3 -Bu bench_unified.py --url "http://127.0.0.1:$base/v1/chat/completions" \
  --model Qwen4-35B-A3B-FP8 --pool all --kind openai --levels "$levels" \
  --warmup 20 --steady 120 --start-cursor "$cursor" --out-prefix "$out"
