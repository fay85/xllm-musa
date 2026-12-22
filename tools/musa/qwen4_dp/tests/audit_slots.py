#!/usr/bin/env python3
"""Match every traced Decode graph step to the rank and slot of its PD pull."""
import argparse
import collections
import json
from pathlib import Path
import re

def audit(logs):
    records = {}
    count = collections.Counter()
    targets = {}
    mismatches = []
    pull = re.compile(r'Decode KV restore request_id=([^,]+), dp_rank=(\d+), linear_slot=(\d+), prompt_tokens=(\d+)')
    step = re.compile(r'PD PLE graph read=(\d+) write=(\d+) position=(\d+) request_id=(\S+)')
    for line in (logs/'decode_0.log').open(errors='replace'):
        m = pull.search(line)
        if m:
            key, rank, slot, length = m.groups()
            records[key] = (int(rank), int(slot), int(length))
    seen = set()
    for f in sorted(logs.glob('decode_*.log')):
        rank = int(f.stem.split('_')[-1])
        for line in f.open(errors='replace'):
            if 'Check failed:' in line or 'Qwen4 PLE cannot advance' in line:
                count['fatal_checks'] += 1
            m = step.search(line)
            if not m:
                continue
            r, w, pos, key = m.groups()
            pos = int(pos)
            count['replays'] += 1
            if key not in records:
                count['unmatched'] += 1
                continue
            saved_rank, slot, length = records[key]
            if (rank, int(r), int(w)) != (saved_rank, slot, slot):
                count['slot_mismatch'] += 1
                if len(mismatches) < 10:
                    mismatches.append((key, rank, r, w, pos, saved_rank, slot, length))
            if key not in seen and pos != length:
                count['first_position_mismatch'] += 1
            seen.add(key)
            if length in (22454, 29335):
                entry = targets.setdefault(key, dict(prompt=length, rank=rank, slot=slot, positions=[]))
                entry['positions'].append(pos)
    return dict(pulls=len(records), traced_requests=len(seen), counts=count, examples=targets, mismatches=mismatches)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('logs', type=Path)
    result = audit(ap.parse_args().logs)
    print(json.dumps(result, indent=2))
    c = result['counts']
    if not result['traced_requests'] or any(c[k] for k in ('unmatched','slot_mismatch','fatal_checks','first_position_mismatch')):
        raise SystemExit(1)
