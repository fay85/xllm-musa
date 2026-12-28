"""Supervise one Qwen4 DP5P-DP3D installation. Defaults match the linked MUSA binary."""
import ipaddress, os, resource, secrets, shutil, signal
import subprocess as sp
import sys, tempfile, time, urllib.request
from pathlib import Path

ROOT = Path("/workspace/qwen4-c24")
_HERE = Path(__file__).resolve().parent
BUILD = _HERE.parents[2] / "build/musa4310" if len(_HERE.parents) >= 3 else _HERE
_DEFAULT_ENGINE = _HERE / "worker" if (_HERE / "worker").is_file() else BUILD / "xllm/xllm"
_DEFAULT_GATEWAY = _HERE / "xllm_master_serving" if (_HERE / "xllm_master_serving").is_file() else BUILD / "xllm_master_serving"
ENGINE = Path(os.getenv("XLLM_ENGINE_BIN") or _DEFAULT_ENGINE)
GATEWAY = Path(os.getenv("XLLM_GATEWAY_BIN") or _DEFAULT_GATEWAY)
FENCED = Path("/workspace/dp/fenced")
BUNDLE = Path("/export/xllm_qwen38_pd_upgrade")
MODEL_ID = "Qwen4-35B-A3B-FP8"
MODEL = Path("/mnt/nfs_shared/models") / MODEL_ID
TOPOLOGY = os.environ.get("TOPOLOGY", "5+3")
if TOPOLOGY == "5+3":
    GPUS = {"prefill": [0, 1, 2, 4, 5], "decode": [3, 6, 7]}
elif TOPOLOGY == "3+1":
    GPUS = {"prefill": [0, 1, 2], "decode": [3]}
elif TOPOLOGY == "2+2":
    GPUS = {"prefill": [0, 1], "decode": [2, 3]}
else:
    raise ValueError("Use TOPOLOGY=5+3, 3+1, or 2+2")
if os.getenv("PREFILL_GPUS") or os.getenv("DECODE_GPUS"):
    def _parse_gpus(name, fallback):
        raw = os.getenv(name)
        if not raw:
            return fallback
        vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
        if not vals or len(vals) != len(set(vals)) or any(v < 0 for v in vals):
            raise ValueError(f"Invalid {name}={raw!r}")
        return vals
    GPUS = {
        "prefill": _parse_gpus("PREFILL_GPUS", GPUS["prefill"]),
        "decode": _parse_gpus("DECODE_GPUS", GPUS["decode"]),
    }
    if set(GPUS["prefill"]) & set(GPUS["decode"]):
        raise ValueError(f"Overlapping PREFILL_GPUS/DECODE_GPUS: {GPUS}")
    expected = tuple(int(x) for x in TOPOLOGY.split("+"))
    if (len(GPUS["prefill"]), len(GPUS["decode"])) != expected:
        raise ValueError(f"GPU counts {GPUS} do not match TOPOLOGY={TOPOLOGY}")
BASE = int(os.environ.get("PORT_BASE", "25100"))
HOST = str(
    ipaddress.IPv4Address(
        os.environ.get("NODE_IP")
        or sp.check_output(["hostname", "-I"], text=True).split()[0]
    )
)
QUEUE = int(os.environ.get("PREFILL_QUEUE_COST_US", "50000"))
STATE = Path("/workspace/qwen4-state")
ACTIVE = STATE / "current"
CHILDREN = {}
stopping = False


def spawn(name, exe, args, env, gpu=None):
    log = ACTIVE / "logs" / (name + ".log")
    mask = None
    if gpu is not None:
        mask = {
            16 * g + i + offset
            for g in (
                [0, 1, 2] if name == "prefill_0" and len(GPUS["prefill"]) == 5 else gpu
            )
            for i in range(16)
            for offset in (0, 128)
        }
        mask &= os.sched_getaffinity(0)
        if not mask:
            raise RuntimeError(f"Empty CPU affinity for GPU {gpu}")
    with log.open("w") as out:
        child = sp.Popen(
            [str(exe), *args],
            env=env,
            stdout=out,
            stderr=sp.STDOUT,
            stdin=sp.DEVNULL,
            start_new_session=True,
            preexec_fn=(lambda: os.sched_setaffinity(0, mask)) if mask else None,
        )
    CHILDREN[name] = child
    (ACTIVE / (name + ".pid")).write_text(str(child.pid))
    print("Started", name, child.pid, flush=True)


def environment():
    shell = "source /workspace/musa4310_1202/activate.sh && env -0"
    raw = sp.check_output(["bash", "-ec", shell]).decode()
    env = dict(item.split("=", 1) for item in raw.rstrip("\0").split("\0"))
    env.update(
        LD_LIBRARY_PATH=env["TVM_FFI_LIB_DIR"] + ":" + env["LD_LIBRARY_PATH"],
        OMP_NUM_THREADS="4",
        TMPDIR=str(ACTIVE / "tmp"),
        XDG_CACHE_HOME=str(ACTIVE / "cache"),
        FLASHINFER_OPS_PATH=str(ROOT / "ops"),
        XLLM_QWEN4_FUSED_PLE="0",
        XLLM_QWEN4_FAST_PD_PLE=os.getenv("XLLM_QWEN4_FAST_PD_PLE", "1"),
        XLLM_QWEN4_ASYNC_PLE=os.getenv("XLLM_QWEN4_ASYNC_PLE", "1"),
        XLLM_QWEN4_HC_FUSED_MAX_ROWS="8",
        XLLM_QWEN4_QSA_FUSED_QKNORM_ROPE=os.getenv("XLLM_QWEN4_QSA_FUSED_QKNORM_ROPE", "1"),
        XLLM_QWEN4_QSA_PAGED=os.getenv("XLLM_QWEN4_QSA_PAGED", "1"),
        XLLM_QWEN4_QSA_MATE_PREFILL=os.getenv("XLLM_QWEN4_QSA_MATE_PREFILL", "1"),
        XLLM_PREFILL_SEND_THREADS="4",
    )
    # Single-host Qwen4 PD always uses the Mooncake MUSA IPC transport.
    env["MC_FORCE_MUSA"] = "1"
    return env


def worker(role, idx, gpu, common_env):
    pf = role == "prefill"
    port = BASE + (10 if pf else 30) + idx
    master = BASE + (100 if pf else 600)
    mc_min = BASE + (200 if pf else 400) + idx * 30
    transfer = BASE + (70 if pf else 85) + idx * 2
    pd = BASE + (50 if pf else 60) + idx
    env = dict(
        common_env,
        MUSA_VISIBLE_DEVICES=str(gpu),
        MTHREADS_VISIBLE_DEVICES=str(gpu),
        XLLM_QWEN4_PURE_DP="1",
        MC_MIN_RPC_PORT=str(mc_min),
        MC_MAX_RPC_PORT=str(mc_min + 25),
    )
    if pf:
        for key in ("XLLM_QWEN4_STAGE_DIAG", "XLLM_QWEN4_ROUTE_DIAG", "XLLM_QWEN4_K2_DIAG"):
            env.pop(key, None)
    if os.getenv("TOOL_DIAGNOSTICS") == "1":
        env["GLOG_vmodule"] = "fast_tokenizer=1"
    # This MUSA build defaults to graph mode on, piecewise prefill off and VMM on.
    # VMM is unsupported here. Keep it disabled for both roles.
    args = [
        f"--node_rank={idx}",
        f"--nnodes={len(GPUS[role])}",
        f"--dp_size={len(GPUS[role])}",
        f"--model={MODEL}",
        f"--model_id={MODEL_ID}",
        f"--host={HOST}",
        "--backend=vlm",
        "--block_size=64",
        "--enable_disagg_pd=true",
        "--enable_native_service_adapter=true",
        "--kv_cache_transfer_mode=PULL",
        f"--etcd_addr={HOST}:{BASE+1}",
        "--etcd_ttl=30",
        "--max_concurrent_requests=64",
        "--limit_image_per_prompt=16",
        "--enable_graph_vmm_pool=false",
        "--max_tokens_for_graph_mode=10240",
        (
            "--disable_graph_warmup=false"
            if pf or os.getenv("DP_WARM", "1") == "1"
            else "--disable_graph_warmup=true"
        ),
        "--usercode_in_pthread=true",
        "--num_request_handling_threads=8",
        "--max_body_size=536870912",
        "--enable_shm=true",
        "--input_shm_size=2048",
        "--logtostderr=true",
        f"--draft_model={MODEL}",
        "--num_speculative_tokens=2",
        f"--mtp_draft_vocab_path={ROOT}/qwen4_draft_vocab_98k_special.txt",
        f"--instance_role={role.upper()}",
        f"--port={port}",
        f"--master_node_addr={HOST}:{master}",
        f"--disagg_pd_port={pd}",
        f"--transfer_listen_port={transfer}",
    ]
    if pf:
        if os.getenv("PROMPT_PROBE") == "1":
            env["GLOG_vmodule"] = ",".join(filter(None, (env.get("GLOG_vmodule"), "disagg_pd_scheduler=1")))
        env.update(
            XLLM_QWEN4_FIXED_HC_PREFILL="1",
            XLLM_HM_HC="2",
            XLLM_QWEN4_DP_KEEP_CHUNK="1",
        )
        if os.getenv("DP_FENCE", "1") == "1":
            env["FLASHINFER_OPS_PATH"] = str(FENCED)
        if idx == 0:
            env.update(
                RAYON_NUM_THREADS="4",
                TOKENIZERS_PARALLELISM="false",
                OMP_WAIT_POLICY="PASSIVE",
                KMP_BLOCKTIME="0",
            )
        env.update(
            XLLM_QWEN4_DP_EARLY_TOKEN=os.getenv("DP_EARLY", "1"),
            XLLM_QWEN4_DP_PAIR=os.getenv("DP_PAIR", "3072"),
            XLLM_QWEN4_DP_HIST_MIN=os.getenv("DP_HIST", "768"),
            XLLM_QWEN4_DP_KEEP_MIN=os.getenv("DP_MIN", "1024"),
            XLLM_QWEN4_DP_KEEP_MS=os.getenv("DP_MS", "425"),
            XLLM_QWEN4_DP_FAST=os.getenv("DP_FAST", "4096"),
            XLLM_QWEN4_DP_PROBE=os.getenv("DP_PROBE", "1"),
            XLLM_QWEN4_DP_KEEP_ONE=os.getenv("DP_KEEP", "1"),
            XLLM_QWEN4_DP_SCORE=os.getenv("DP_SCORE", "1"),
            XLLM_QWEN4_ASYNC_PREFILL_DP=os.getenv("DP_ASYNC", "1"),
            XLLM_QWEN4_DP_BALANCE_IDLE=os.getenv("XLLM_QWEN4_DP_BALANCE_IDLE", "1"),
            XLLM_QWEN4_DP_B2=os.getenv("DP_B2", "1"),
            XLLM_QWEN4_DP_PREFIX_WAIT_MS=os.getenv("DP_WAIT", "1200"),
            XLLM_GDN_SINGLEPASS_CKPT="0",
            XLLM_QWEN4_UNPAGED_PREFILL_GRAPH="1",
        )
        args += [
            "--max_memory_utilization=0.85",
            "--enable_prefill_piecewise_graph=true",
            "--musa_prefill_graph_max_entries=8",
            f"--host_blocks_factor={os.getenv('PREFILL_HOST_BLOCKS_FACTOR', '2' if TOPOLOGY == '3+1' else '6')}",
            "--max_cache_size=25769803776",
            "--max_linear_state_cache_slots=128",
            "--max_tokens_per_chunk_for_prefill=2048",
            f"--max_seqs_per_batch={len(GPUS['prefill'])*2}",
            "--max_tokens_per_batch=8192",
            "--enable_schedule_overlap=false",
            "--max_encoder_cache_size=4096",
        ]
    else:
        env.update(
            XLLM_MUSA_FA3_GQA8_DECODE_SPLITS=os.getenv("DP_SPLITS", "8"),
            XLLM_QWEN4_DP_COMBINED=os.getenv("DP_COMBINED", "1"),
            XLLM_MUSA_FUSED_MOE_MIN_TOKENS=os.getenv(
                "XLLM_MUSA_FUSED_MOE_MIN_TOKENS", "24"
            ),
        )
        if os.getenv("KV_DIAGNOSTICS") == "1":
            env["GLOG_vmodule"] = ",".join(filter(None, (env.get("GLOG_vmodule"), "disagg_pd_scheduler=1,qwen4_ple=1")))
        args += [
            "--enable_prefix_cache=" + os.getenv("DECODE_CACHE", "true"),
            "--max_cache_size=19327352832",
            f"--max_linear_state_cache_slots={os.getenv('DECODE_LINEAR_SLOTS', '24' if TOPOLOGY == '3+1' else '16')}",
            "--max_tokens_per_chunk_for_prefill=10240",
            f"--max_seqs_per_batch={os.getenv('DECODE_MAX_SEQS', str(max(24, len(GPUS['decode'])*12)) if TOPOLOGY == '3+1' else str(len(GPUS['decode'])*12))}",
            "--max_encoder_cache_size=0",
            "--enable_schedule_overlap="
            + os.getenv(
                "DECODE_OVERLAP", "false" if len(GPUS["decode"]) == 1 else "true"
            ),
        ]
    return args, env


def run():
    for path in (ENGINE, GATEWAY):
        if not os.access(path, os.X_OK):
            raise FileNotFoundError(path)
    if not 1024 <= BASE <= 64900 or QUEUE <= 0:
        raise ValueError("Bad port base or queue cost")
    os.umask(0o077)
    limit = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(limit, 524288), limit))
    STATE.mkdir(exist_ok=True)
    here = Path(tempfile.mkdtemp(dir=STATE, prefix="service-"))
    for sub in ("logs", "cache", "tmp", "tokenizer"):
        (here / sub).mkdir()
    ACTIVE.unlink(missing_ok=True)
    ACTIVE.symlink_to(here)
    (here / "supervisor.pid").write_text(str(os.getpid()))
    for f in (
        "tokenizer_config.json",
        "config.json",
        "tokenizer.json",
        "generation_config.json",
    ):
        if not (MODEL / f).is_file():
            raise FileNotFoundError(MODEL / f)
        (here / "tokenizer" / f).symlink_to(MODEL / f)
    shutil.copyfile(
        MODEL / "chat_template.jinja", here / "tokenizer/chat_template.jinja"
    )
    client = f"http://{HOST}:{BASE+1}"
    peer = f"http://127.0.0.1:{BASE+2}"
    cluster = "qwen4-dp"
    workers = environment()
    spawn(
        "etcd",
        BUNDLE / "bin/etcd",
        [
            f"--name={cluster}",
            f"--data-dir={here}/etcd",
            f"--listen-client-urls={client}",
            f"--advertise-client-urls={client}",
            f"--listen-peer-urls={peer}",
            f"--initial-advertise-peer-urls={peer}",
            f"--initial-cluster={cluster}={peer}",
            f"--initial-cluster-token={secrets.token_hex(16)}",
        ],
        os.environ.copy(),
    )
    time.sleep(3)
    if CHILDREN["etcd"].poll() is not None:
        raise RuntimeError("etcd failed to start")
    route = [
        "--timeout_ms=60000",
        "--tool_call_parser=qwen3_coder",
        "--reasoning_parser=qwen35",
        "--server_host=127.0.0.1",
        f"--etcd_addr={HOST}:{BASE+1}",
        f"--tokenizer_path={here}/tokenizer",
        "--block_size=64",
        "--logtostderr=true",
        "--batch_credit_max_grant_units=65536",
        "--batch_credit_safety_permyriad=10000",
        "--batch_credit_max_grant_units_per_router_tenant=65536",
        "--internal_api_token=" + secrets.token_hex(32),
        "--kv_route_mode=ENFORCED",
        "--kv_route_enforced_gate_open=true",
        "--kv_route_enforced_bucket_permyriad=10000",
        "--kv_route_decode_request_cost_us=50000",
        "--default_request_deadline_ms=900000",
        "--max_request_deadline_ms=900000",
        "--provider_adjacency_max_decode_degree=5",
        f"--kv_route_prefill_queue_cost_us={QUEUE}",
        "--kv_route_prefill_token_cost_us=75",
        "--kv_route_bytes_per_token=20480",
        "--native_multimodal_passthrough=true",
    ]
    if os.getenv("TOOL_DIAGNOSTICS") == "1":
        # Record tool name, choice and write timing, never argument contents.
        route.append("--request_stages_success_sample_permyriad=10000")
    gateway_env = dict(
        os.environ,
        LD_LIBRARY_PATH=str(BUNDLE / "lib/service"),
        XLLM_SERVICE_OPTIMISTIC_KV_BLOCKS="64000",
    )
    # Keep the previous prefix when the predicted benefit of moving is small.
    gateway_env.setdefault("XLLM_SERVICE_PREFIX_LOCALITY_US", "153600")
    spawn(
        "router",
        GATEWAY,
        route + [f"--http_server_port={BASE}", f"--rpc_server_port={BASE+3}"],
        gateway_env,
    )
    spawn(
        "coordinator",
        GATEWAY,
        route
        + [
            "--service_deployment_role=COORDINATOR",
            f"--http_server_port={BASE+4}",
            f"--rpc_server_port={BASE+5}",
            "--num_threads=8",
        ],
        gateway_env,
    )
    for role in ("decode", "prefill"):
        for i, gpu in enumerate(GPUS[role]):
            args, env = worker(role, i, gpu, workers)
            path = ENGINE
            print("Launching", role, path, gpu, flush=True)
            spawn(f"{role}_{i}", path, args, env, [gpu])
    ready = False
    while not stopping:
        for name, child in CHILDREN.items():
            if child.poll() is not None:
                raise RuntimeError(
                    f"{name} exited with {child.returncode}. See {here}/logs/{name}.log"
                )
        if not ready and healthy():
            ready = True
            print("READY", GPUS, "port", BASE, flush=True)
        time.sleep(2)


def healthy():
    try:
        for role in GPUS:
            if (
                b"Started server process"
                not in (ACTIVE / "logs" / f"{role}_0.log").read_bytes()
            ):
                return False
        for role in ("router", "coordinator"):
            if (
                b"LinkInstance succeeded"
                not in (ACTIVE / "logs" / f"{role}.log").read_bytes()
            ):
                return False
        with urllib.request.urlopen(
            f"http://127.0.0.1:{BASE}/readyz", timeout=4
        ) as resp:
            return resp.status == 200
    except (OSError, ValueError):
        return False


def shutdown(*unused):
    global stopping
    stopping = True


if __name__ == "__main__":
    if sys.argv[1:] == ["health"]:
        sys.exit(0 if healthy() else 1)
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    try:
        run()
    finally:
        for child in CHILDREN.values():
            if child.poll() is None:
                child.terminate()
        end = time.monotonic() + 25
        for child in CHILDREN.values():
            try:
                child.wait(timeout=max(0, end - time.monotonic()))
            except sp.TimeoutExpired:
                child.kill()
                child.wait()
