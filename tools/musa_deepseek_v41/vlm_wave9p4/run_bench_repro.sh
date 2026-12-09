#!/usr/bin/env bash
# End-to-end host reproduction script for DeepSeek-V4.1-Flash VLM (Wave 9P4):
#   1. GPU zero-occupancy guard
#   2. Start runtime container + 8-rank xllm VLM service (start_vlm_wave9p4.sh)
#   3. Strict deterministic QA (sim_0001.jpg x2 + 17*23=391)
#   4. Official xllm_bench_sim_bundle/bench.py (cases_real + optional cases_simple)
#   5. Summary vs Wave 4.6b baseline + DSpark acceptance rate
#   6. Automatic container cleanup & post-cleanup GPU check
#
# Example:
#   HOST_IP=10.121.32.9 \
#   BIN_SRC=/data/nfs_shared/jiaming.wang/ag_r25_c32_goal_20261203/bin/xllm_vlm_wave9p \
#   ASIO_SRC=/data/nfs_shared/jiaming.wang/ag_r25_c32_goal_20261203/bin/libasio_vlm_w46b.so \
#   OUT_DIR=/tmp/xllm_vlm_wave9p4_repro \
#   bash tools/musa_deepseek_v41/vlm_wave9p4/run_bench_repro.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
START_SCRIPT="${START_SCRIPT:-${SCRIPT_DIR}/start_vlm_wave9p4.sh}"

HOST_IP="${HOST_IP:-$(hostname -I | awk '{print $1}')}"
PORT="${PORT:-30088}"
MASTER_PORT="${MASTER_PORT:-31088}"
IMAGE="${IMAGE:-xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked}"
MODEL="${MODEL:-/data/nfs_shared/models/DeepSeek-V4.1-Flash-1017-W4AFP8-mt}"
MODEL_ID="${MODEL_ID:-DeepSeek-V4.1-Flash-1017-W4AFP8-mt}"
MAX_MEM_UTIL="${MAX_MEM_UTIL:-0.785}"
PREFILL_CHUNK="${PREFILL_CHUNK:-16384}"
W6C_CACHE_BF16_MAX_MB="${W6C_CACHE_BF16_MAX_MB:-5400}"
ENABLE_NUMA_PIN="${ENABLE_NUMA_PIN:-1}"
XLLM_DSV41_MATE_WS_CACHE="${XLLM_DSV41_MATE_WS_CACHE:-1}"
XLLM_DSV41_INDEXER_PLAN_DECODE="${XLLM_DSV41_INDEXER_PLAN_DECODE:-1}"
XLLM_W5_SWA_COLD_ADMIT="${XLLM_W5_SWA_COLD_ADMIT:-1}"
PREBUILT_DIR="${SCRIPT_DIR}/custom_kernels/prebuilt"
resolve_asset_dir() {
  local override="$1" local_sub="$2" nfs_fallback="$3"
  if [[ -n "${override}" ]]; then
    echo "${override}"
  elif [[ -d "${PREBUILT_DIR}/${local_sub}" ]]; then
    echo "${PREBUILT_DIR}/${local_sub}"
  else
    echo "${nfs_fallback}"
  fi
}

DENSE_PREQUANT_DIR="$(resolve_asset_dir "${DENSE_PREQUANT_DIR:-}" "dense_prequant_fused" "/data/nfs_shared/jiaming.wang/dsv41_flash_opt/assets/dense_prequant_fused")"
W4A8_W9P_DIR="$(resolve_asset_dir "${W4A8_W9P_DIR:-}" "w4a8_wave9p" "/data/nfs_shared/jiaming.wang/ag_r25_c32_goal_20261203/assets/w4a8_wave9p")"
W4A8_W8_DIR="$(resolve_asset_dir "${W4A8_W8_DIR:-}" "w4a8_wave8" "/data/nfs_shared/jiaming.wang/ag_r25_c32_goal_20261203/assets/w4a8_wave8")"
IDX_SQMMA_DIR="$(resolve_asset_dir "${IDX_SQMMA_DIR:-}" "idx_sqmma_wave8k" "/data/nfs_shared/jiaming.wang/ag_r25_c32_goal_20261203/assets/idx_sqmma_wave8k")"
V41_ASSETS_DIR="$(resolve_asset_dir "${V41_ASSETS_DIR:-}" "v41_assets" "/opt/xllm/v41_assets")"
BIN_SRC="${BIN_SRC:?Please set BIN_SRC=/path/to/xllm}"
ASIO_SRC="${ASIO_SRC:?Please set ASIO_SRC=/path/to/libasio.so}"
BENCH_DIR="${BENCH_DIR:-/data/nfs_shared/zhangyu/bench/xllm_bench_sim_bundle}"
BENCH="${BENCH_DIR}/bench.py"
OUT_DIR="${OUT_DIR:-/tmp/xllm_vlm_wave9p4_repro_$(date +%Y%m%d_%H%M%S)}"
WORKERS="${WORKERS:-1,2,4,8,16}"
REAL_SECONDS="${REAL_SECONDS:-60}"
RUN_SIMPLE="${RUN_SIMPLE:-1}"
SIMPLE_SECONDS="${SIMPLE_SECONDS:-30}"
CTR="${CTR:-xllm_vlm_wave9p4_repro}"
XLLM_BIN_DIR="/tmp/xllm_vlm_wave9p4_bin"

cleanup() {
  docker rm -f "${CTR}" >/dev/null 2>&1 || true
  sleep 4
  echo "=== CLEANUP GPU CHECK ==="
  mthreads-gmi | grep -E "Driver Version|MiB|No running" || true
}
trap cleanup EXIT

test -x "${BIN_SRC}"
test -f "${ASIO_SRC}"
test -f "${BENCH}"
test -f "${START_SCRIPT}"

echo "=== ENVIRONMENT METADATA ==="
hostname
mthreads-gmi | grep -E "Driver Version" || true
sha256sum "${BIN_SRC}" "${ASIO_SRC}"

mkdir -p "${OUT_DIR}"
cp -f "${START_SCRIPT}" "${OUT_DIR}/start_vlm_wave9p4.sh"
chmod +x "${OUT_DIR}/start_vlm_wave9p4.sh"
docker rm -f "${CTR}" >/dev/null 2>&1 || true

wait_gpu_clean() {
  for _ in $(seq 1 40); do
    if python3 - <<'PY'
import re, subprocess, sys
txt = subprocess.check_output("mthreads-gmi", shell=True, text=True)
mems = [int(x) for x in re.findall(r"(\d+)MiB\(", txt)]
procs = subprocess.check_output(
    "ps -eo pid,comm,args | grep -E 'bin/xllm|prefill/xllm|decode/xllm|sglang|vllm|flexmoe' | grep -vE 'grep|zstd|tar |rsync|cp |defunct|docker-build|docker build' || true",
    shell=True, text=True).strip()
sys.exit(0 if len(mems) >= 8 and max(mems[:8]) <= 500 and not procs else 1)
PY
    then return 0; fi
    sleep 2
  done
  echo "ERROR: GPUs are not idle (mem > 500 MiB or active serving process found)."
  exit 1
}

wait_gpu_clean
echo "GPU_ZERO_GUARD_OK"

MOUNT_ARGS=(-v /dev:/dev)
if [[ -d /data/nfs_shared ]]; then
  MOUNT_ARGS+=(-v /data/nfs_shared:/data/nfs_shared)
fi
for extra_dir in "${OUT_DIR}" "${BENCH_DIR}" "${MODEL}" "${DENSE_PREQUANT_DIR}" "${W4A8_W9P_DIR}" "${W4A8_W8_DIR}" "${IDX_SQMMA_DIR}" "${V41_ASSETS_DIR}"; do
  if [[ -d "${extra_dir}" && "${extra_dir}" != /data/nfs_shared* && "${extra_dir}" != /opt/xllm* ]]; then
    MOUNT_ARGS+=(-v "${extra_dir}:${extra_dir}")
  fi
done

docker run -d --name "${CTR}" \
  --network host --ipc host --privileged \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --shm-size=64g \
  "${MOUNT_ARGS[@]}" \
  "${IMAGE}" sleep infinity >/dev/null

docker exec "${CTR}" mkdir -p "${XLLM_BIN_DIR}"
docker cp "${BIN_SRC}" "${CTR}:${XLLM_BIN_DIR}/xllm"
docker cp "${ASIO_SRC}" "${CTR}:${XLLM_BIN_DIR}/libasio.so"
docker exec "${CTR}" chmod +x "${XLLM_BIN_DIR}/xllm"

docker exec \
  -e MODEL="${MODEL}" \
  -e MODEL_ID="${MODEL_ID}" \
  -e XLLM_BIN_DIR="${XLLM_BIN_DIR}" \
  -e MAX_MEM_UTIL="${MAX_MEM_UTIL}" \
  -e PREFILL_CHUNK="${PREFILL_CHUNK}" \
  -e W6C_CACHE_BF16_MAX_MB="${W6C_CACHE_BF16_MAX_MB}" \
  -e DENSE_PREQUANT_DIR="${DENSE_PREQUANT_DIR}" \
  -e W4A8_W9P_DIR="${W4A8_W9P_DIR}" \
  -e W4A8_W8_DIR="${W4A8_W8_DIR}" \
  -e IDX_SQMMA_DIR="${IDX_SQMMA_DIR}" \
  -e V41_ASSETS_DIR="${V41_ASSETS_DIR}" \
  -e ENABLE_NUMA_PIN="${ENABLE_NUMA_PIN}" \
  -e XLLM_DSV41_MATE_WS_CACHE="${XLLM_DSV41_MATE_WS_CACHE}" \
  -e XLLM_DSV41_INDEXER_PLAN_DECODE="${XLLM_DSV41_INDEXER_PLAN_DECODE}" \
  -e XLLM_W5_SWA_COLD_ADMIT="${XLLM_W5_SWA_COLD_ADMIT}" \
  "${CTR}" bash "${OUT_DIR}/start_vlm_wave9p4.sh" "${OUT_DIR}" "${HOST_IP}" "${PORT}" "${MASTER_PORT}"

echo "=== STEP 1: STRICT DETERMINISTIC QA ==="
HOST_IP="${HOST_IP}" PORT="${PORT}" MODEL_ID="${MODEL_ID}" BENCH_DIR="${BENCH_DIR}" OUT_DIR="${OUT_DIR}" python3 - <<'PY'
import base64, json, os, urllib.request

url = f"http://{os.environ['HOST_IP']}:{os.environ['PORT']}/v1/chat/completions"
model = os.environ["MODEL_ID"]
img_path = os.path.join(os.environ["BENCH_DIR"], "images", "sim_0001.jpg")
img = base64.b64encode(open(img_path, "rb").read()).decode()

def ask(msgs, mt=64):
    req = urllib.request.Request(
        url,
        data=json.dumps({
            "model": model,
            "messages": msgs,
            "max_tokens": mt,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=120).read())["choices"][0]["message"]["content"]

m1 = [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}},
    {"type": "text", "text": "Describe this room concisely in 2 sentences."},
]}]
q1 = ask(m1, 64)
q2 = ask(m1, 64)
q_math = ask([{"role": "user", "content": "What is 17 * 23? Answer with just the number."}], 16).strip()

det = (q1 == q2)
ref_ok = (
    q1.startswith("This image depicts a ")
    and "wooden door" in q1
    and len(q1) >= 80
    and not q1.startswith(".")
)
math_ok = ("391" in q_math)
qa_res = {
    "ok": bool(det and ref_ok and math_ok),
    "det": det,
    "ref_ok": ref_ok,
    "math_ok": math_ok,
    "q1": q1,
    "q2": q2,
    "q_math": q_math,
}
with open(os.path.join(os.environ["OUT_DIR"], "qa_strict.json"), "w") as f:
    json.dump(qa_res, f, indent=2, ensure_ascii=False)
print(f"QA_STRICT: OK={qa_res['ok']} DET={det} REF={ref_ok} MATH={q_math!r}", flush=True)
print(f"QA_Q1: {q1!r}", flush=True)
assert qa_res["ok"], f"QA FAILED: {qa_res}"
PY

echo "=== STEP 2: OFFICIAL BENCH: cases_real (workers=${WORKERS}, seconds=${REAL_SECONDS}) ==="
docker exec "${CTR}" python3 "${BENCH}" \
  --url "http://${HOST_IP}:${PORT}/v1/chat/completions" \
  --model "${MODEL_ID}" \
  --kind xllm \
  --dataset real \
  --workers "${WORKERS}" \
  --seconds "${REAL_SECONDS}" \
  --out "${OUT_DIR}/xllm_w9p4_vlm_real_${REAL_SECONDS}s.json" | tee "${OUT_DIR}/xllm_w9p4_vlm_real_${REAL_SECONDS}s.log"

ALIVE1=$(docker exec "${CTR}" pgrep -cf "${XLLM_BIN_DIR}/xllm" || echo 0)
echo "ALIVE_AFTER_REAL=${ALIVE1}"
test "${ALIVE1}" -eq 8

if [[ "${RUN_SIMPLE}" == "1" ]]; then
  echo "=== STEP 3: OFFICIAL BENCH: cases_simple (workers=${WORKERS}, seconds=${SIMPLE_SECONDS}) ==="
  docker exec "${CTR}" python3 "${BENCH}" \
    --url "http://${HOST_IP}:${PORT}/v1/chat/completions" \
    --model "${MODEL_ID}" \
    --kind xllm \
    --dataset simple \
    --workers "${WORKERS}" \
    --seconds "${SIMPLE_SECONDS}" \
    --out "${OUT_DIR}/xllm_w9p4_vlm_simple_${SIMPLE_SECONDS}s.json" | tee "${OUT_DIR}/xllm_w9p4_vlm_simple_${SIMPLE_SECONDS}s.log"

  ALIVE2=$(docker exec "${CTR}" pgrep -cf "${XLLM_BIN_DIR}/xllm" || echo 0)
  echo "ALIVE_AFTER_SIMPLE=${ALIVE2}"
  test "${ALIVE2}" -eq 8
fi

echo "=== STEP 4: SUMMARY VS WAVE 4.6B BASELINE & DSPARK ACCEPTANCE ==="
OUT_DIR="${OUT_DIR}" REAL_SECONDS="${REAL_SECONDS}" SIMPLE_SECONDS="${SIMPLE_SECONDS}" RUN_SIMPLE="${RUN_SIMPLE}" python3 - <<'PY'
import json, os, re

root = os.environ["OUT_DIR"]
real_s = os.environ["REAL_SECONDS"]
simp_s = os.environ["SIMPLE_SECONDS"]
run_simple = os.environ["RUN_SIMPLE"] == "1"
base = {
    ("real",   1): (450.7, 16.1, 0.47),
    ("real",   4): (588.1, 49.1, 0.72),
    ("real",   8): (719.5, 86.1, 0.84),
    ("real",  16): (801.9, 136.1, 1.08),
    ("simple", 1): (358.1, 16.9, 0.47),
    ("simple", 4): (440.0, 50.4, 0.73),
    ("simple", 8): (464.6, 71.5, 1.02),
    ("simple",16): (521.9, 105.9, 1.35),
}
files = [("real", f"xllm_w9p4_vlm_real_{real_s}s.json")]
if run_simple:
    files.append(("simple", f"xllm_w9p4_vlm_simple_{simp_s}s.json"))

total_err = 0
for ds, fn in files:
    for r in json.load(open(os.path.join(root, fn))):
        w = r["workers"]
        tt, tp, rp = r["ttft_p50_ms"], r["tpot_p50_ms"], r["rps"]
        total_err += r["err"]
        if (ds, w) in base:
            bt, bp, br = base[(ds, w)]
            print(f"{ds:6s} C={w:2d}: ok={r['ok']:3d} err={r['err']:2d} TTFT={tt:6.1f}ms ({bt/tt:4.2f}x) TPOT={tp:5.1f}ms ({bp/tp:4.2f}x) RPS={rp:4.2f} ({rp/br:4.2f}x) hit={r['cache_hit_pct']:5.2f}%", flush=True)
        else:
            print(f"{ds:6s} C={w:2d}: ok={r['ok']:3d} err={r['err']:2d} TTFT={tt:6.1f}ms TPOT={tp:5.1f}ms RPS={rp:4.2f} hit={r['cache_hit_pct']:5.2f}%", flush=True)
print(f"TOTAL_ERR={total_err}", flush=True)

txt = open(os.path.join(root, "rank0.log"), errors="ignore").read()
real_acc = real_prop = simp_acc = simp_prop = 0
real_n = simp_n = 0
for line in txt.splitlines():
    if "record_type: sequence_terminal" not in line:
        continue
    m_pt = re.search(r"prompt_tokens: (\d+)", line)
    m_gt = re.search(r"generated_tokens: (\d+)", line)
    m_acc = re.search(r"speculative_accepted_tokens: (\d+)", line)
    m_prop = re.search(r"speculative_proposed_tokens: (\d+)", line)
    if not (m_pt and m_gt and m_acc and m_prop):
        continue
    pt, gt, acc, prop = int(m_pt.group(1)), int(m_gt.group(1)), int(m_acc.group(1)), int(m_prop.group(1))
    if gt < 80:
        continue
    if pt > 1000:
        real_acc += acc; real_prop += prop; real_n += 1
    else:
        simp_acc += acc; simp_prop += prop; simp_n += 1
if real_prop:
    print(f"DSPARK_AR real  : {real_acc}/{real_prop} = {100.0*real_acc/real_prop:.2f}% (n={real_n})", flush=True)
if simp_prop:
    print(f"DSPARK_AR simple: {simp_acc}/{simp_prop} = {100.0*simp_acc/simp_prop:.2f}% (n={simp_n})", flush=True)
PY
echo "=== REPRO_DONE (${OUT_DIR}) ==="
