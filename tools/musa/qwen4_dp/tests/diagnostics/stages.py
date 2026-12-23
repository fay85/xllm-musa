"""Summarize graph counters and first nonfinite BF16 samples on an idle run."""
import argparse
import json
import struct
from pathlib import Path

NAMES = ("layer_input", "ple_output", "attention_input", "gdn_output",
         "qsa_output", "moe_input", "moe_output", "layer_output")


def read_header(path):
    with path.open("rb") as f:
        header = struct.unpack("<256i", f.read(1024))
    hits = []
    for i, name in enumerate(NAMES):
        offset = 128 + i * 12
        step, layer, tokens, row, column, code, stage = header[offset:offset+7]
        if code:
            assert stage == i
            hits.append(dict(step=step, layer=layer, stage=name, tokens=tokens,
                             row=row, column=column, sequence=row//3,
                             kind={1: "nan", 2: "+inf", 3: "-inf"}[code]))
    return dict(steps=header[64], batches={i: header[80+i] for i in range(1, 14)},
                counts=dict(zip(NAMES, header[96:104])), first=hits)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    service = Path((args.run/"service").read_text().strip())
    rows = {}
    for pid_file in sorted(service.glob("decode_*.pid")):
        pid = int(pid_file.read_text())
        r = read_header(service/"tmp"/f"qwen4-route-{pid}.bin")
        rows[pid_file.stem] = r
        print(pid_file.stem, r["steps"], r["counts"], r["first"])
    args.out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
