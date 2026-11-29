# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch one rendered rank group or its matching 4.3.8 control plane."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import time
from urllib.request import ProxyHandler, build_opener

from render_verified_role import require_sha

ETCD_SHA256 = "17d19f93c2919f9f40f650521a56417508770ea1a658e62ef80919286a7ee79d"
B_ROUTER_SHA256 = "5ade8b09391c7fced1f286ef83d4f078d668c3e83b4f21f6b3ebeae724c45ee5"
TOKEN = "[TASK_TOKEN]"


def control_plan(cfg, output, control, legacy):
    host, ports = cfg["control_host"], cfg["control_ports"]
    etcd = f"http://{host}:{ports['etcd']}"
    peer = f"http://127.0.0.1:{ports['etcd_peer']}"
    etcd_binary = control / "bin/etcd"
    etcd_command = [
        str(etcd_binary), "--name=xllm32k", f"--data-dir={output/'etcd-data'}",
        f"--listen-client-urls={etcd}", f"--advertise-client-urls={etcd}",
        f"--listen-peer-urls={peer}", f"--initial-advertise-peer-urls={peer}",
        f"--initial-cluster=xllm32k={peer}",
    ]
    plan = [{"name": "etcd", "argv": etcd_command, "env": {"LD_LIBRARY_PATH": str(control/"lib")}}]
    assets = {etcd_binary: ETCD_SHA256}
    gate = cfg["control_router_preinit"]
    model_tokenizer = Path(cfg["model"]) / "tokenizer.json"
    assets[model_tokenizer] = gate["tokenizer_sha256"]

    def prefix(binary, role):
        return [
            str(binary), f"--server_host={host}", f"--etcd_addr={host}:{ports['etcd']}",
            f"--etcd_namespace={cfg['namespace']}", f"--http_server_port={ports[role+'_http']}",
            f"--rpc_server_port={ports[role+'_rpc']}",
        ]

    if "legacy_router_sha256" in cfg:
        if legacy is None:
            raise ValueError("Scenario A requires the recorded legacy Router directory")
        binary = legacy / "bin/xllm_master_serving"
        assets[binary] = cfg["legacy_router_sha256"]
        assets[legacy/"lib/librust_tokenizers.so"] = cfg["legacy_rust_tokenizer_sha256"]
        command = prefix(binary, "router") + [
            f"--tokenizer_path={cfg['model']}", "--block_size=128", "--load_balance_policy=RR",
            "--logtostderr=true", f"--internal_api_token={TOKEN}",
        ]
        plan.append({"name": "router", "argv": command,
                     "env": {"LD_LIBRARY_PATH": str(legacy/"lib"),
                             "XLLM_ROUTER_TRACE_NATIVE_ONE_TOKEN": "1"}})
    else:
        binary = control / "bin/xllm_master_serving"
        assets[binary] = B_ROUTER_SHA256
        assets[Path(gate["so"])] = gate["sha256"]
        rust = control / "lib/librust_tokenizers.so"
        assets[rust] = gate["rust_sha256"]
        for role in ("router", "coordinator"):
            command = prefix(binary, role) + [
                f"--service_deployment_role={role.upper()}", f"--tokenizer_path={cfg['model']}",
                "--block_size=128", "--logtostderr=true", f"--internal_api_token={TOKEN}",
                "--native_pd_routing_policy=STATIC_BUCKET", "--kv_route_mode=DISABLED",
                "--load_balance_policy=CAR",
            ]
            env = {"LD_LIBRARY_PATH": str(control/"lib")}
            if role == "router":
                overrides = cfg["control_flag_overrides"]
                for key in ("default_request_deadline_ms", "flow_max_queue_wait_ms", "max_request_deadline_ms"):
                    command.append(f"--{key}={overrides[key]}")
                env.update(LD_PRELOAD=gate["so"], XLLM_ROUTER_PREINIT_TOKENIZER_PATH=str(model_tokenizer),
                           XLLM_ROUTER_PREINIT_TOKENIZER_LIBRARY=str(rust),
                           XLLM_ROUTER_PREINIT_TOKENIZER_COUNT="16")
            plan.append({"name": role, "argv": command, "env": env})
    return plan, assets


def ranks_plan(cfg):
    ranks = cfg["ranks"]
    if [row["rank"] for row in ranks] != list(range(8)):
        raise ValueError("Expected exactly eight local ranks")
    binary = cfg["rank_binary"]
    jobs = []
    for row in ranks:
        if row["command"][0] != binary or f"--node_rank={row['rank']}" not in row["command"]:
            raise ValueError("Rank argv disagrees with the role binding")
        jobs.append({"name": f"rank{row['rank']}", "argv": row["command"], "env": row["environment"]})
    return jobs, {Path(binary): cfg["rank_binary_sha256"]}


class Session:
    def __init__(self, deadline, output):
        self.deadline = deadline
        self.output = output
        self.children = []
        self.stopping = False
        self.http = build_opener(ProxyHandler({}))

    def stop(self, *_):
        self.stopping = True

    def start(self, job, token):
        if self.stopping or time.time() >= self.deadline:
            raise RuntimeError("The local role lease has ended")
        env = os.environ.copy()
        env.pop("LD_PRELOAD", None)
        env.update(job["env"])
        argv = [arg.replace(TOKEN, token) for arg in job["argv"]]
        with (self.output/(job["name"]+".log")).open("xb", buffering=0) as log:
            child = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
        self.children.append((job["name"], child))

    def running(self):
        return all(proc.poll() is None for _, proc in self.children)

    def ready(self, probes, timeout):
        limit = min(self.deadline, time.time() + timeout)
        while not self.stopping and time.time() < limit and self.running():
            try:
                for target, port in probes:
                    if port is not None:
                        with socket.create_connection((target, port), timeout=1):
                            pass
                    else:
                        with self.http.open(target, timeout=1) as response:
                            if response.status != 200:
                                raise OSError(f"Not ready: {target}")
                return
            except OSError:
                time.sleep(0.5)
        raise RuntimeError("Timed out waiting for the matching control plane")

    def close(self):
        children = list(reversed(self.children))
        for _, proc in children:
            if proc.poll() is None:
                proc.terminate()
        until = time.monotonic() + 30
        for _, proc in children:
            try:
                proc.wait(timeout=max(0, until - time.monotonic()))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        return {name: proc.returncode for name, proc in children}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("part", choices=("control", "ranks"))
    cli.add_argument("--config", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--control-root", type=Path)
    cli.add_argument("--legacy-root", type=Path)
    cli.add_argument("--stop-at", type=datetime.fromisoformat)
    cli.add_argument("--plan-only", action="store_true")
    args = cli.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.part == "control":
        if args.control_root is None or cfg["role"] != "DECODE":
            cli.error("Control launch needs the D role and --control-root")
        jobs, assets = control_plan(cfg, args.output, args.control_root, args.legacy_root)
    else:
        jobs, assets = ranks_plan(cfg)
    if args.plan_only:
        print(json.dumps({"jobs": jobs, "asset_sha256": {str(p): h for p, h in assets.items()}}, indent=2))
        return

    if args.stop_at is None or args.stop_at.utcoffset() is None:
        cli.error("Supply --stop-at as an ISO timestamp with its timezone")
    deadline = args.stop_at.timestamp()
    remaining = deadline - time.time()
    if remaining <= 0:
        cli.error("The requested lease has already ended")
    if args.part == "control" and "control_flag_overrides" in cfg:
        duration = max(cfg["control_flag_overrides"].values()) / 1000
        if remaining < duration + 900:
            cli.error("The B lease cannot cover its frozen Router lifetime and setup")
    for path, digest in assets.items():
        require_sha(path, digest)
    args.output.mkdir()
    host, ports = cfg["control_host"], cfg["control_ports"]
    if "legacy_router_sha256" in cfg:
        probes = [(host, ports["router_rpc"])]
    else:
        probes = [(f"http://{host}:{ports['router_http']}/livez", None),
                  (f"http://{host}:{ports['coordinator_http']}/readyz", None)]
    state = Session(deadline, args.output)
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, state.stop)
    token = secrets.token_urlsafe(32)
    (args.output/"commands.json").write_text(json.dumps(jobs, indent=2) + "\n")
    try:
        if args.part == "control":
            state.start(jobs[0], token)
            state.ready([(f"http://{host}:{ports['etcd']}/health", None)], 30)
            for job in jobs[1:]:
                state.start(job, token)
            state.ready(probes, 90)
        else:
            state.ready(probes, 180)
            for job in jobs:
                state.start(job, token)
        while not state.stopping and time.time() < deadline and state.running():
            time.sleep(0.5)
        if not state.stopping and time.time() < deadline:
            raise RuntimeError("An owned process exited before the role lease ended")
    finally:
        codes = state.close()
        (args.output/"finished.json").write_text(json.dumps({"exit_codes": codes}, indent=2) + "\n")


if __name__ == "__main__":
    main()
