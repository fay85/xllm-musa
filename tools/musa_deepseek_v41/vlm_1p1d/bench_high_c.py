#!/usr/bin/env python3
"""High-concurrency (>16 workers) VLM benchmark client using exact official cases_real.jsonl & bench.py logic.

Unlike official bench.py (which caps sel = workers_ordered[:min(w_cnt, 16)]), this standalone
client spawns w_cnt concurrent worker threads by staggering across the 16 real worker streams
of cases_real.jsonl with identical payload, headers, streaming SSE parsing, and metrics.
"""
import argparse
import json
import os
import sys
import threading
import time

BENCH_DIR = "/data/nfs_shared/zhangyu/bench/xllm_bench_sim_bundle"
sys.path.insert(0, BENCH_DIR)
import bench as official_bench  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", default="xllm")
    ap.add_argument("--dataset", default="real", choices=["real", "simple"])
    ap.add_argument("--workers", default="16,20,24,32,48,56")
    ap.add_argument("--seconds", type=int, default=45)
    ap.add_argument("--warmup-requests", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=100)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--token", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    img_dir = os.path.join(BENCH_DIR, "images")
    b64_cache = official_bench.load_images_b64(img_dir)
    data_path = official_bench.DEFAULT_DATASETS[args.dataset]
    cases = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            c["_parsed"] = official_bench.parse_case_messages(c["messages"])
            cases.append(c)

    by_worker = {}
    for c in cases:
        by_worker.setdefault(c["worker"], []).append(c)
    for w in by_worker:
        by_worker[w].sort(key=lambda x: x["ts"])
    workers_ordered = sorted(by_worker, key=lambda k: -len(by_worker[k]))
    n_base = len(workers_ordered)
    print(f"Loaded {len(cases)} cases across {n_base} base workers (high-C client).", flush=True)

    headers = {"Content-Type": "application/json"}
    if args.token:
        headers["Authorization"] = f"Bearer {args.token}"

    worker_levels = [int(x) for x in args.workers.split(",") if x.strip()]
    results = []

    for w_cnt in worker_levels:
        # Light warmup
        for i in range(args.warmup_requests):
            wid = workers_ordered[i % n_base]
            body = official_bench.build_payload(
                by_worker[wid][0], args.model, args.kind, b64_cache,
                args.max_tokens, True, False,
            )
            official_bench.send_one(args.url, body, headers, args.timeout)

        stop_at = time.perf_counter() + args.seconds
        out_records = []
        lock = threading.Lock()
        replicas_per_base = (w_cnt + n_base - 1) // n_base

        def worker_loop(slot_idx):
            wid = workers_ordered[slot_idx % n_base]
            seq = by_worker[wid]
            rep = slot_idx // n_base
            stride = max(1, len(seq) // max(1, replicas_per_base))
            idx = (rep * stride) % len(seq)
            while time.perf_counter() < stop_at:
                body = official_bench.build_payload(
                    seq[idx % len(seq)], args.model, args.kind, b64_cache,
                    args.max_tokens, True, False,
                )
                idx += 1
                rec = official_bench.send_one(args.url, body, headers, args.timeout)
                with lock:
                    out_records.append(rec)

        threads = [threading.Thread(target=worker_loop, args=(i,)) for i in range(w_cnt)]
        t_start = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        elapsed = time.perf_counter() - t_start

        ok = [r for r in out_records if r["ok"]]
        ttfts = [r["ttft"] for r in ok if r.get("ttft") is not None]
        tpots = []
        for r in ok:
            ct = (r.get("usage") or {}).get("completion_tokens")
            if isinstance(ct, int) and ct > 1 and r.get("ttft") is not None:
                tpots.append((r["total"] - r["ttft"]) / (ct - 1))

        ptot = sum((r.get("usage") or {}).get("prompt_tokens", 0) or 0 for r in ok)
        pcache = sum(
            (((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            for r in ok
        )
        row = {
            "kind": args.kind,
            "dataset": args.dataset,
            "workers": w_cnt,
            "elapsed_s": round(elapsed, 2),
            "n": len(out_records),
            "ok": len(ok),
            "err": len(out_records) - len(ok),
            "err_rate": round((len(out_records) - len(ok)) / max(1, len(out_records)), 4),
            "ttft_p50_ms": official_bench.percentile(ttfts, 0.50),
            "ttft_p95_ms": official_bench.percentile(ttfts, 0.95),
            "tpot_p50_ms": official_bench.percentile(tpots, 0.50),
            "tpot_p95_ms": official_bench.percentile(tpots, 0.95),
            "rps": round(len(ok) / max(elapsed, 1e-6), 2),
            "prompt_tokens": ptot,
            "cached_tokens": pcache,
            "cache_hit_pct": round(100.0 * pcache / ptot, 2) if ptot else None,
            "errs": list({r.get("err") for r in out_records if not r["ok"]})[:3],
        }
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Saved high-C results to {args.out}", flush=True)
    print("HIGH_C_DONE", flush=True)


if __name__ == "__main__":
    main()
