#!/usr/bin/env bash
# P/D defaults: concurrency 8, ten warm-ups, 20k input, 16k shared, 1024 output.
# Extra arguments go to vl_bench.py (e.g. --requests 16 --out FILE).
# Usage: bench.sh [pd|standalone] [9k|20k|32k] [CONCURRENCY] [vl_bench.py arguments...]
# Images are disabled by default; use --num-images N to include them.
#
# isl/shared/osl: if you do not pass --isl/--shared/--osl on the CLI, this
# script reads isl from the prompts JSON or infers it from the filename.
# Override with GLM5_ISL / GLM5_SHARED / GLM5_OSL or their VL_ equivalents.
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
mode=${1:-}
if [[ $mode == pd || $mode == standalone ]]; then
  shift
elif [[ -z ${GLM5_URL:-}${GLM5_HOST:-}${GLM5_PORT:-}${VL_MASTER_URL:-}${VL_HOST:-}${VL_MASTER_HTTP_PORT:-} &&
        -s $kit/pd_logs/prefill/pids.txt && -s $kit/pd_logs/decode/pids.txt ]]; then
  mode=pd
fi
if [[ $mode == pd ]]; then
  export GLM5_URL=${GLM5_URL:-http://10.121.34.85:28888}
  export GLM5_LOG_DIR=$kit/pd_logs/prefill
  export GLM5_CONC=${GLM5_CONC:-${VL_CONC:-8}}
  export GLM5_OSL=${GLM5_OSL:-${VL_OSL:-1024}}
  export GLM5_PD_BENCH=1
  echo "Prefill: $GLM5_LOG_DIR/rank_0.log"
  echo "Decode:  $kit/pd_logs/decode/rank_0.log"
fi
source "$(dirname "$0")/env.sh"

# A size argument selects its prepared dataset. With no size argument,
# honor an explicit prompts path and otherwise use the 20k dataset.
preset_isl=20000
explicit_size=0
case ${1:-} in
  9k|20k|32k)
    preset_isl=$(( ${1%k} * 1000 ))
    explicit_size=1
    shift
    ;;
esac
preset_prompts="$kit/vl_prompts_isl${preset_isl}_img0_prefix_cache_0.8.json"
if [[ $explicit_size == 1 || -z ${GLM5_PROMPTS:-}${VL_PROMPTS:-} ]]; then
  PROMPTS=$preset_prompts
fi
if [[ $PROMPTS == "$preset_prompts" ]]; then
  SHARED=${GLM5_SHARED:-${VL_SHARED:-$((preset_isl * 4 / 5))}}
elif [[ $mode == pd ]]; then
  SHARED=${GLM5_SHARED:-${VL_SHARED:-16000}}
fi

if [[ $# -gt 0 && "$1" != -* ]]; then
  concurrency=$1
  shift
else
  concurrency=${CONC:-1}
fi
requests=${REQUESTS:-$concurrency}

has_isl=0
has_shared=0
has_osl=0
has_num_images=0
for a in "$@"; do
  case "$a" in
    --isl|--isl=*) has_isl=1 ;;
    --shared|--shared=*) has_shared=1 ;;
    --osl|--osl=*) has_osl=1 ;;
    --num-images|--num-images=*) has_num_images=1 ;;
  esac
done

auto_args=()
if [[ $has_isl == 0 ]]; then
  json_isl=""
  if [[ -f "$PROMPTS" ]]; then
    read -r json_isl < <(
      python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
isl = d.get("isl", "")
print("" if isl in (None, "") else isl)
' "$PROMPTS"
    ) || true
  fi
  base=$(basename "$PROMPTS")
  case "$base" in
    *isl2048*|*2k*)
      [[ -z $json_isl ]] && json_isl=2048
      ;;
    *text20k*|*20k_pm1k*|*20k_img*)
      [[ -z $json_isl ]] && json_isl=22035
      ;;
    *isl40960*|*40k*)
      [[ -z $json_isl ]] && json_isl=40960
      ;;
    *)
      [[ -z $json_isl ]] && json_isl=${ISL:-2048}
      ;;
  esac
  [[ -n ${VL_ISL-} ]] && json_isl=$VL_ISL
  [[ -n ${GLM5_ISL-} ]] && json_isl=$GLM5_ISL

  if [[ $has_isl == 0 && -n $json_isl ]]; then
    auto_args+=(--isl "$json_isl")
  fi
fi

if [[ $has_shared == 0 ]]; then
  auto_args+=(--shared "${SHARED:-0}")
fi
if [[ $has_osl == 0 ]]; then
  auto_args+=(--osl "${OSL:-1}")
fi
if [[ $has_num_images == 0 ]]; then
  auto_args+=(--num-images "${NUM_IMAGES:-0}")
fi

if [[ ${#auto_args[@]} -gt 0 ]]; then
  echo "bench.sh: auto args -> ${auto_args[*]} (PROMPTS=$PROMPTS)" >&2
fi

if [[ $PROMPTS == "$preset_prompts" ]]; then
  # vl_bench rebuilds its input file when a different size or count is requested.
  prompt_dir=$(mktemp -d)
  trap 'rm -rf -- "$prompt_dir"' EXIT
  cp -- "$PROMPTS" "$prompt_dir/"
  PROMPTS="$prompt_dir/${PROMPTS##*/}"
fi

python3 -u "$KIT_DIR/vl_bench.py" --url "$MASTER_URL" --model "$MODEL_ID" --tokenizer "$MODEL" \
  --data-dir "$DATA_DIR" --prompts "$PROMPTS" --server-log-dir "$LOG_DIR" \
  --concurrency "$concurrency" --requests "$requests" --warm "$WARM" \
  --warm-master "$WARM_MASTER" --warm-closed "$WARM_CLOSED" \
  "${auto_args[@]}" "$@"
