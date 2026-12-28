#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Supervise independent single-device Qwen4 VLM engines without a PD gateway."""

import argparse
import fcntl
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import resource
import signal
import socket
import subprocess
import sys
import time
from typing import Any
import urllib.request

ROOT = Path(os.environ.get("XLLM_ROOT", "/workspace/xllm-mt-main"))
sys.path.insert(0, str(ROOT))
from scripts.logger import logger

ENGINE = ROOT / "build/musa4310/xllm/xllm"
MODEL_ID = "Qwen4-35B-A3B-FP8"
MODEL = Path("/mnt/nfs_shared/models") / MODEL_ID
DRAFT = Path("/workspace/qwen4-c24/qwen4_draft_vocab_98k_special.txt")
FENCED = Path("/workspace/dp/fenced")
ACTIVATE = Path("/workspace/musa4310_1202/activate.sh")
HERE = Path(__file__).resolve().parent
STATE = HERE / "state"
STOPPING = False


def _interrupt(signum: int, frame: Any) -> None:
    global STOPPING
    STOPPING = True


def _sha256(file: Path) -> str:
    checksum = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0,1,2,3", help="One, four or eight distinct device IDs")
    parser.add_argument("--base", type=int, default=31100)
    parser.add_argument("--host", default=os.getenv("NODE_IP"), help="Internal node IPv4 address")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--startup-timeout", type=int, default=1200)
    parser.add_argument("--synthetic-warmup", action="store_true",
                        help="Opt into native graph warmup instead of capture on real requests")
    parser.add_argument("--dry-run", action="store_true", help="Validate paths and print a plan, no devices or sockets")
    args = parser.parse_args()
    args.gpus = [int(x) for x in args.gpus.split(",")]
    if len(args.gpus) not in (1, 4, 8) or len(set(args.gpus)) != len(args.gpus):
        parser.error("Use one probe GPU, four replicas or eight replicas, without duplicates")
    if min(args.gpus) < 0 or max(args.gpus) > 7:
        parser.error("Expected GPU IDs 0 through 7")
    if args.base < 1024 or args.base + 100 + 20 * len(args.gpus) >= 65536:
        parser.error("Base port out of range")
    if args.startup_timeout < 1:
        parser.error("Startup timeout must be positive")
    if args.host is None:
        args.host = subprocess.check_output(["hostname", "-I"], text=True).split()[0]
    args.host = str(ipaddress.IPv4Address(args.host))
    args.run_dir = (args.run_dir or STATE / f"run-{args.base}-{os.getpid()}").resolve()
    return args


def _profile(args: argparse.Namespace) -> dict[str, Any]:
    if not os.access(ENGINE, os.X_OK):
        raise FileNotFoundError(ENGINE)
    if not FENCED.is_dir():
        raise FileNotFoundError(FENCED)
    if (MODEL / "chat_template.json").exists():
        raise RuntimeError("chat_template.json would override the official Jinja file")
    files = [ENGINE, ACTIVATE, DRAFT, MODEL / "chat_template.jinja", MODEL / "config.json",
             MODEL / "tokenizer.json", MODEL / "tokenizer_config.json", MODEL / "model.safetensors.index.json"]
    hashes = {str(f): _sha256(f) for f in files}
    template = (MODEL / "chat_template.jinja").read_text()
    if not all(key in template for key in ("render_tools", "tool_calls", "enable_thinking", "sort(attribute=")):
        raise ValueError("Expected the complete official Qwen4 chat template")
    engines = []
    for index, gpu in enumerate(args.gpus):
        port = args.base + index
        master = args.base + 100 + index * 20
        name = f"local_{index}"
        run = args.run_dir / name
        env = {
            "MUSA_VISIBLE_DEVICES": str(gpu),
            "MTHREADS_VISIBLE_DEVICES": str(gpu),
            "OMP_NUM_THREADS": "4",
            "RAYON_NUM_THREADS": "4",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_WAIT_POLICY": "PASSIVE",
            "KMP_BLOCKTIME": "0",
            "TMPDIR": str(run / "tmp"),
            "XDG_CACHE_HOME": str(run / "cache"),
            "FLASHINFER_OPS_PATH": str(FENCED),
            "XLLM_QWEN4_FUSED_PLE": "0",
            "XLLM_QWEN4_FAST_PD_PLE": "0",
            "XLLM_QWEN4_HC_FUSED_MAX_ROWS": "8",
            "XLLM_QWEN4_FIXED_HC_PREFILL": "1",
            "XLLM_HM_HC": "2",
            "XLLM_GDN_SINGLEPASS_CKPT": "0",
            "XLLM_QWEN4_UNPAGED_PREFILL_GRAPH": "1",
            "XLLM_QWEN4_QSA_PAGED": os.getenv("XLLM_QWEN4_QSA_PAGED", "1"),
            "XLLM_QWEN4_QSA_MATE_PREFILL": os.getenv("XLLM_QWEN4_QSA_MATE_PREFILL", "1"),
            "XLLM_MUSA_FA3_GQA8_DECODE_SPLITS": "8",
        }
        command = [
            str(ENGINE), f"--model={MODEL}", f"--model_id={MODEL_ID}", "--backend=vlm",
            "--instance_role=DEFAULT", "--enable_disagg_pd=false", "--dp_size=1",
            "--nnodes=1", "--node_rank=0", f"--host={args.host}", f"--port={port}",
            f"--master_node_addr={args.host}:{master}", "--tool_call_parser=qwen3_coder",
            "--block_size=64", "--enable_prefix_cache=true", "--num_speculative_tokens=2",
            f"--draft_model={MODEL}", f"--mtp_draft_vocab_path={DRAFT}",
            "--enable_graph_vmm_pool=false", "--enable_prefill_piecewise_graph=true",
            "--disable_graph_warmup=" + ("false" if args.synthetic_warmup else "true"),
            "--musa_prefill_graph_max_entries=8", "--max_tokens_for_graph_mode=10240",
            "--enable_schedule_overlap=false", "--max_memory_utilization=0.85",
            "--max_cache_size=25769803776", "--max_linear_state_cache_slots=48",
            "--max_seqs_per_batch=8", "--max_tokens_per_batch=8192",
            "--max_tokens_per_chunk_for_prefill=2048", "--max_encoder_cache_size=4096",
            "--max_concurrent_requests=64", "--limit_image_per_prompt=16",
            "--usercode_in_pthread=true", "--num_request_handling_threads=8",
            "--max_body_size=536870912", "--enable_shm=true", "--input_shm_size=2048",
            "--logtostderr=true",
        ]
        engines.append(dict(name=name, gpu=gpu, port=port, master=master, command=command,
                            env=env, url=f"http://127.0.0.1:{port}"))
    return dict(model=MODEL_ID, hashes=hashes, profile=f"{len(engines)}xDP1", engines=engines,
                run_dir=str(args.run_dir), synthetic_warmup=args.synthetic_warmup)


def _runtime_env() -> dict[str, str]:
    raw = subprocess.check_output(["bash", "-ec", 'source "$1" && env -0', "activate", str(ACTIVATE)])
    env = dict(item.split("=", 1) for item in raw.decode().rstrip("\0").split("\0"))
    env["LD_LIBRARY_PATH"] = env["TVM_FFI_LIB_DIR"] + ":" + env["LD_LIBRARY_PATH"]
    for key in list(env):
        if key.startswith(("XLLM_QWEN4_DP_", "XLLM_PD_", "MC_", "XLLM_SERVICE_")) or key in {
            "XLLM_QWEN4_PURE_DP", "XLLM_QWEN4_ASYNC_PREFILL_DP", "XLLM_MUSA_GDN_INT8_CKPT",
        }:
            del env[key]
    return env


def _healthy(base: str) -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(base + "/health", timeout=2) as response:
            return response.status == 200 and json.load(response).get("status") == "healthy"
    except (OSError, ValueError):
        return False


def _shutdown(children: dict[str, subprocess.Popen]) -> None:
    for child in children.values():
        if child.poll() is None:
            child.terminate()
    deadline = time.monotonic() + 30
    for child in children.values():
        try:
            child.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def _serve(args: argparse.Namespace, profile: dict[str, Any]) -> None:
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    resource.setrlimit(resource.RLIMIT_NOFILE, (524288 if hard < 0 else min(524288, hard), hard))
    STATE.mkdir(parents=True, exist_ok=True)
    locks = []
    for gpu in sorted(args.gpus):
        lock = (STATE / f"gpu-{gpu}.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    for engine in profile["engines"]:
        for port in [engine["port"], engine["master"]]:
            with socket.socket() as sock:
                sock.bind(("", port))
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=False)
    (run / "logs").mkdir()
    (run / "supervisor.pid").write_text(str(os.getpid()) + "\n")
    (run / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    (run / "tokenizer").symlink_to(MODEL, target_is_directory=True)
    logger.info("Profile %s, state %s", profile["profile"], run)
    common = _runtime_env()
    children = {}
    try:
        for engine in profile["engines"]:
            if STOPPING:
                return
            name, gpu = engine["name"], engine["gpu"]
            for sub in ("tmp", "cache"):
                (run / name / sub).mkdir(parents=True)
            allowed = os.sched_getaffinity(0)
            mask = allowed & {16 * gpu + core + offset for core in range(16) for offset in (0, 128)}
            if not mask:
                mask = allowed
            with (run / "logs" / f"{name}.log").open("x") as output:
                child = subprocess.Popen(engine["command"], cwd=run / name, env={**common, **engine["env"]},
                                         stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                         start_new_session=True,
                                         preexec_fn=lambda cpus=mask: os.sched_setaffinity(0, cpus))
            children[name] = child
            (run / f"{name}.pid").write_text(str(child.pid) + "\n")
            logger.info("Started %s GPU %s pid %d at %s", name, gpu, child.pid, engine["url"])
        deadline = time.monotonic() + args.startup_timeout
        ready = False
        while not STOPPING:
            for name, child in children.items():
                if child.poll() is not None:
                    raise RuntimeError(f"{name} exited with {child.returncode}, see {run}/logs/{name}.log")
            if not ready and all(_healthy(e["url"]) for e in profile["engines"]):
                ready = True
                (run / "READY").write_text("\n".join(e["url"] for e in profile["engines"]) + "\n")
                logger.info("READY %s", [e["url"] for e in profile["engines"]])
            if not ready and time.monotonic() > deadline:
                raise TimeoutError(f"Startup exceeded {args.startup_timeout}s, see {run}/logs")
            time.sleep(2)
    finally:
        (run / "READY").unlink(missing_ok=True)
        _shutdown(children)


def main() -> None:
    args = _parse_args()
    profile = _profile(args)
    if args.dry_run:
        print(json.dumps(profile, indent=2))
        return
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGINT, _interrupt)
    _serve(args, profile)


if __name__ == "__main__":
    main()
