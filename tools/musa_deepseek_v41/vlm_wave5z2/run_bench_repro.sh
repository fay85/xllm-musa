#!/usr/bin/env bash
# End-to-end host reproduction script for DeepSeek-V4.1-Flash VLM (Wave 5Z2):
#   1. GPU zero-occupancy guard
#   2. Start runtime container + 8-rank xllm VLM service
#   3. Strict deterministic QA (sim_0001.jpg x2 + 17*23=391)
#   4. Official xllm_bench_sim_bundle/bench.py (cases_real 180s + cases_simple 60s)
#   5. Summary vs Wave 4.6b baseline (16/16 check) + DSpark acceptance rate
#   6. Automatic container cleanup & post-cleanup GPU check
#
# Example:
#   HOST_IP=10.121.32.9 \
#   BIN_SRC=/path/to/output/xllm \
#   ASIO_SRC=/path/to/output/libasio.so \
#   BENCH_DIR=/data/nfs_shared/zhangyu/bench/xllm_bench_sim_bundle \
#   OUT_DIR=/tmp/xllm_vlm_wave5z2_repro \
#   bash tools/musa_deepseek_v41/vlm_wave5z2/run_bench_repro.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
START_SCRIPT="${START_SCRIPT:-${SCRIPT_DIR}/start_vlm_wave5z2.sh}"

HOST_IP="${HOST_IP:-$(hostname -I | awk '{print $1}')}"
PORT="${PORT:-30088}"
MASTER_PORT="${MASTER_PORT:-31088}"
IMAGE="${IMAGE:-xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked}"
MODEL="${MODEL:-/data/nfs_shared/models/DeepSeek-V4.1-Flash-1017-W4AFP8-mt}"
MODEL_ID="${MODEL_ID:-DeepSeek-V4.1-Flash-1017-W4AFP8-mt}"
DENSE_PREQUANT_DIR="${DENSE_PREQUANT_DIR:-/data/nfs_shared/jiaming.wang/dsv41_flash_opt/assets/dense_prequant_fused}"
BIN_SRC="${BIN_SRC:?Please set BIN_SRC=/path/to/xllm}"
ASIO_SRC="${ASIO_SRC:?Please set ASIO_SRC=/path/to/libasio.so}"
BENCH_DIR="${BENCH_DIR:-/data/nfs_shared/zhangyu/bench/xllm_bench_sim_bundle}"
BENCH="${BENCH_DIR}/bench.py"
OUT_DIR="${OUT_DIR:-/tmp/xllm_vlm_wave5z2_repro_$(date +%Y%m%d_%H%M%S)}"
WORKERS="${WORKERS:-1,4,8,16}"
REAL_SECONDS="${REAL_SECONDS:-180}"
SIMPLE_SECONDS="${SIMPLE_SECONDS:-60}"
CTR="${CTR:-xllm_vlm_wave5z2_repro}"
XLLM_BIN_DIR="/tmp/xllm_vlm_wave5z2_bin"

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
cp -f "${START_SCRIPT}" "${OUT_DIR}/start_vlm_wave5z2.sh"
chmod +x "${OUT_DIR}/start_vlm_wave5z2.sh"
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
for extra_dir in "${OUT_DIR}" "${BENCH_DIR}" "${MODEL}" "${DENSE_PREQUANT_DIR}"; do
  if [[ -d "${extra_dir}" && "${extra_dir}" != /data/nfs_shared* ]]; then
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
  -e DENSE_PREQUANT_DIR="${DENSE_PREQUANT_DIR}" \
  "${CTR}" bash "${OUT_DIR}/start_vlm_wave5z2.sh" "${OUT_DIR}" "${HOST_IP}" "${PORT}" "${MASTER_PORT}"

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
    and "wooden door on the left" in q1
    and "desk" in q1
    and ("Three figures" in q1 or "Three people" in q1)
    and not q1.startswith(".")
)
math_ok = ("391" in q_math)
qa_res = {
    "pass": bool(det and ref_ok and math_ok),
    "det": det,
    "clean_ref_match": ref_ok,
    "math_ok": math_ok,
    "q1": q1,
    "q2": q2,
    "q_math": q_math,
}
with open(os.path.join(os.environ["OUT_DIR"], "qa_strict.json"), "w") as f:
    json.dump(qa_res, f, indent=2, ensure_ascii=False)
print(f"QA_STRICT: PASS={qa_res['pass']} DET={det} CLEAN_REF={ref_ok} MATH={q_math!r}", flush=True)
print(f"QA_Q1: {q1!r}", flush=True)
assert qa_res["pass"], f"QA FAILED: {qa_res}"
PY

echo "=== STEP 2: OFFICIAL BENCH 1/2: cases_real (workers=${WORKERS}, seconds=${REAL_SECONDS}) ==="
docker exec "${CTR}" python3 "${BENCH}" \
  --url "http://${HOST_IP}:${PORT}/v1/chat/completions" \
  --model "${MODEL_ID}" \
  --kind xllm \
  --dataset real \
  --workers "${WORKERS}" \
  --seconds "${REAL_SECONDS}" \
  --out "${OUT_DIR}/xllm_w5_vlm_real_${REAL_SECONDS}s.json" | tee "${OUT_DIR}/xllm_w5_vlm_real_${REAL_SECONDS}s.log"

ALIVE1=$(docker exec "${CTR}" pgrep -cf "${XLLM_BIN_DIR}/xllm" || echo 0)
echo "ALIVE_AFTER_REAL=${ALIVE1}"
test "${ALIVE1}" -eq 8

echo "=== STEP 3: OFFICIAL BENCH 2/2: cases_simple (workers=${WORKERS}, seconds=${SIMPLE_SECONDS}) ==="
docker exec "${CTR}" python3 "${BENCH}" \
  --url "http://${HOST_IP}:${PORT}/v1/chat/completions" \
  --model "${MODEL_ID}" \
  --kind xllm \
  --dataset simple \
  --workers "${WORKERS}" \
  --seconds "${SIMPLE_SECONDS}" \
  --out "${OUT_DIR}/xllm_w5_vlm_simple_${SIMPLE_SECONDS}s.json" | tee "${OUT_DIR}/xllm_w5_vlm_simple_${SIMPLE_SECONDS}s.log"

ALIVE2=$(docker exec "${CTR}" pgrep -cf "${XLLM_BIN_DIR}/xllm" || echo 0)
echo "ALIVE_AFTER_SIMPLE=${ALIVE2}"
test "${ALIVE2}" -eq 8

echo "=== STEP 4: SUMMARY VS WAVE 4.6B BASELINE & DSPARK ACCEPTANCE ==="
OUT_DIR="${OUT_DIR}" REAL_SECONDS="${REAL_SECONDS}" SIMPLE_SECONDS="${SIMPLE_SECONDS}" python3 - <<'PY'
import json, os, re

root = os.environ["OUT_DIR"]
real_s = os.environ["REAL_SECONDS"]
simp_s = os.environ["SIMPLE_SECONDS"]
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
passes = 0
total_err = 0
checked = 0
for ds, fn in [("real", f"xllm_w5_vlm_real_{real_s}s.json"), ("simple", f"xllm_w5_vlm_simple_{simp_s}s.json")]:
    for r in json.load(open(os.path.join(root, fn))):
        w = r["workers"]
        tt, tp, rp = r["ttft_p50_ms"], r["tpot_p50_ms"], r["rps"]
        total_err += r["err"]
        if (ds, w) in base:
            bt, bp, br = base[(ds, w)]
            dt = (tt / bt - 1.0) * 100.0
            dp = (tp / bp - 1.0) * 100.0
            dr = (rp / br - 1.0) * 100.0
            t_ok = (tt <= bt * 0.70 and r["err"] == 0)
            p_ok = (tp <= bp * 0.70 and r["err"] == 0)
            passes += int(t_ok) + int(p_ok)
            checked += 2
            print(f"{ds:6s} C={w:2d}: ok={r['ok']:3d} err={r['err']:2d} TTFT={tt:5.1f}ms ({dt:+5.1f}% {'PASS' if t_ok else 'MISS'}) TPOT={tp:5.1f}ms ({dp:+5.1f}% {'PASS' if p_ok else 'MISS'}) RPS={rp:4.2f} ({dr:+5.1f}%) hit={r['cache_hit_pct']:5.2f}%", flush=True)
        else:
            print(f"{ds:6s} C={w:2d}: ok={r['ok']:3d} err={r['err']:2d} TTFT={tt:5.1f}ms TPOT={tp:5.1f}ms RPS={rp:4.2f} hit={r['cache_hit_pct']:5.2f}%", flush=True)
print(f"SCORE_VS_W46B_30PCT: {passes}/{checked} PASS | TOTAL_ERR={total_err}", flush=True)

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
    if gt != 100:
        continue
    if pt > 1000:
        real_acc += acc; real_prop += prop; real_n += 1
    else:
        simp_acc += acc; simp_prop += prop; simp_n += 1
if real_prop:
    print(f"DSPARK_AR real  : {real_acc}/{real_prop} = {100.0*real_acc/real_prop:.2f}% ({1.0+5.0*real_acc/real_prop:.4f} tok/step, n={real_n})", flush=True)
if simp_prop:
    print(f"DSPARK_AR simple: {simp_acc}/{simp_prop} = {100.0*simp_acc/simp_prop:.2f}% ({1.0+5.0*simp_acc/simp_prop:.4f} tok/step, n={simp_n})", flush=True)
PY
echo "=== REPRO_DONE (${OUT_DIR}) ==="
