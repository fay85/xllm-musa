# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render all eight measured rank commands from a local 4.3.8 asset binding."""
import argparse
import hashlib
from ipaddress import IPv4Address
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROLES = json.loads((HERE / "verified_role_templates.json").read_text())["roles"]
PLACEHOLDER = re.compile(r"@([A-Z][A-Z0-9_]*)@")
SHA = re.compile(r"[a-f0-9]{64}")


def render(role_name, bindings, locally_rebuilt_sha256=None):
    profile = ROLES[role_name]
    if not isinstance(bindings, dict):
        raise ValueError("Role bindings must be a JSON object")
    needed = profile["required_bindings"]
    missing, unknown = set(needed) - bindings.keys(), bindings.keys() - set(needed)
    if missing or unknown:
        raise ValueError(f"Missing role bindings {sorted(missing)}; unknown keys {sorted(unknown)}")
    for name, kind in needed.items():
        value = bindings[name]
        if not isinstance(value, str) or not value or any(mark in value for mark in "\x00\r\n"):
            raise ValueError(f"Invalid binding value for {name}")
        if kind == "IPv4":
            IPv4Address(value)
        elif kind in {"file", "directory"} and not Path(value).is_absolute():
            raise ValueError(f"{name} must be an absolute path inside the container")
    if bindings["P_IP"] == bindings["D_IP"]:
        raise ValueError("P and D need distinct addresses")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", bindings["NAMESPACE"]):
        raise ValueError("NAMESPACE must contain only letters, digits, periods, underscores or dashes")
    if locally_rebuilt_sha256 is not None and SHA.fullmatch(locally_rebuilt_sha256) is None:
        raise ValueError("Use a lowercase SHA-256 for a locally rebuilt ELF")

    def substitute(value):
        return PLACEHOLDER.sub(lambda match: bindings[match[1]], value)

    template = profile["rank_template"]
    result = {key: value for key, value in profile.items()
              if key not in {"rank_template", "rank_slots", "required_bindings"}}
    for key in ("rank_binary", "model", "control_host", "namespace"):
        result[key] = substitute(profile[key])
    result["control_router_preinit"] = dict(profile["control_router_preinit"])
    result["control_router_preinit"]["so"] = substitute(profile["control_router_preinit"]["so"])
    result["measured_rank_binary_sha256"] = profile["rank_binary_sha256"]
    result["rank_binary_sha256"] = locally_rebuilt_sha256 or profile["rank_binary_sha256"]
    ranks = []
    for slot in profile["rank_slots"]:
        argv = template["argv"].copy()
        for index, value in slot["argv"].items():
            argv[int(index)] = value
        command = [substitute(value) for value in argv]
        env = {key: substitute(value) for key, value in (template["env"] | slot["env"]).items()}
        if command[0] != result["rank_binary"] or f"--node_rank={slot['rank']}" not in command:
            raise ValueError("Rank command disagrees with its binary or rank binding")
        ranks.append({"rank": slot["rank"], "command": command, "environment": env})
    if [item["rank"] for item in ranks] != list(range(8)):
        raise ValueError("The role must contain all eight ranks in the recorded order")
    result["ranks"] = ranks
    return result


def require_sha(path, expected):
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            hasher.update(block)
    if hasher.hexdigest() != expected:
        raise ValueError(f"Asset SHA-256 mismatch at {path}")


def verify_assets(rendered, bindings):
    preinit = rendered["control_router_preinit"]
    require_sha(Path(rendered["rank_binary"]), rendered["rank_binary_sha256"])
    require_sha(Path(preinit["so"]), preinit["sha256"])
    require_sha(Path(rendered["model"]) / "tokenizer.json", preinit["tokenizer_sha256"])
    if rendered["profile_name"] in {"A_P_16K_FOUR_ROWS", "A_P_16K_FOUR_ROWS_SHARED_QDQ"}:
        record = json.loads((HERE / "four_row_indexer_binding.json").read_text())
        provider = Path(bindings["INDEXER_AOT_DIR"])
        for name, expected in record["combined_provider_sha256"].items():
            require_sha(provider / name, expected)
    for key, kind in ROLES[rendered["profile_name"]]["required_bindings"].items():
        if key == "RUN_DIRECTORY":
            continue
        if kind == "directory" and not Path(bindings[key]).is_dir():
            raise FileNotFoundError(bindings[key])
        if kind == "file" and not Path(bindings[key]).is_file():
            raise FileNotFoundError(bindings[key])


def main():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("role", choices=sorted(ROLES))
    command.add_argument("--describe-bindings", action="store_true")
    command.add_argument("--bindings", type=Path)
    command.add_argument("--output", type=Path)
    command.add_argument("--rebuilt-elf-sha256")
    command.add_argument("--verify-assets", action="store_true")
    args = command.parse_args()
    if args.describe_bindings:
        print(json.dumps(ROLES[args.role]["required_bindings"], indent=2))
        return
    if args.bindings is None or args.output is None:
        command.error("Rendering requires --bindings and a new --output file")
    bindings = json.loads(args.bindings.read_text())
    result = render(args.role, bindings, args.rebuilt_elf_sha256)
    if args.verify_assets:
        verify_assets(result, bindings)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
