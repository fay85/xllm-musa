"""Read L0 BF16 statistics, frozen on the first affected forward per worker."""
import argparse
import json
import struct
from pathlib import Path

NAMES = ('input', 'normed', 'lowrank', 'injection', 'gate', 'normed_after',
         'attention_input', 'moe_input', 'router', 'expert_ids')


def read(path):
    with path.open('rb') as f:
        h = struct.unpack('<2048i', f.read(8192))
    result = dict(steps=h[64], frozen=h[120], samples={})
    for slot, name in enumerate(NAMES):
        start = 320 + 160 * slot
        step, rows, width, stage = h[start:start + 4]
        if not step or (h[120] and step != h[120]):
            continue
        assert 1 <= rows <= 39
        a = h[start + 4:start + 4 * (rows + 1)]
        peak = list(a[1::4])
        if stage != 14:
            peak = [struct.unpack('<f', struct.pack('<I', i << 16))[0] for i in peak]
        result['samples'][name] = dict(
            step=step, rows=rows, width=width, invalid=a[::4], nan=a[3::4],
            unequal=a[2::4], max_id_or_finite_magnitude=peak)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    service = Path((args.run / 'service').read_text().strip())
    result = {}
    for pidfile in sorted(service.glob('decode_*.pid')):
        pid = int(pidfile.read_text())
        item = read(service / 'tmp' / f'qwen4-route-{pid}.bin')
        result[pidfile.stem] = item
        print(pidfile.stem, item['steps'], item['frozen'],
              [(k, v['step'], sum(v['invalid']), sum(v['unequal']))
               for k, v in item['samples'].items()])
    args.out.write_text(json.dumps(result, indent=2))
