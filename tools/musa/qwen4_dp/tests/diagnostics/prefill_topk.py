"""Check the production gate against stable BF16 ranking around the batch cutoff.

Use a single idle, visible MUSA device and the serving FLASHINFER_OPS_PATH.
Torch topk(8) is diagnostic only, since its order among equal values can vary.
"""
import hashlib
import json
import os
from pathlib import Path

import torch
import torch_musa  # noqa: F401
import tvm_ffi


def main():
    if torch.musa.device_count() != 1:
        raise RuntimeError("Expose one test GPU via MUSA_VISIBLE_DEVICES")
    path = (Path(os.environ["FLASHINFER_OPS_PATH"]) /
            "xllm_musa_topk_gating" / "xllm_musa_topk_gating.so")
    module = tvm_ffi.load_module(str(path))
    op = module["xllm_musa_topk_softmax"]

    def gate(x):
        weights = torch.empty((len(x), 8), device=x.device, dtype=torch.float32)
        ids = torch.empty_like(weights, dtype=torch.int32)
        op(weights, ids, x, True, 0.0, weights.reshape(-1), False)
        return ids, weights

    results = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": {}}
    gen = torch.Generator().manual_seed(42)
    for n in (1255, 1338, 2048, 2049, 2510, 2676, 4096, 8192, 16384):
        scores = (torch.randn((n, 256), generator=gen) * 3).bfloat16()
        scores[::97] = 0
        # Include nontrivial ties across the 8th expert boundary.
        scores[1::97, :7] = 20
        scores[1::97, 7:10] = 18
        x = scores.to("musa")
        ids, weights = gate(x)
        small_ids, small_weights = zip(*(gate(t) for t in x.split(2048)))
        torch_ids = x.float().softmax(-1).topk(8, dim=-1).indices.cpu()
        ids, weights = ids.long().cpu(), weights.cpu()
        assert torch.equal(ids, torch.cat(small_ids).long().cpu()), n
        assert torch.equal(weights, torch.cat(small_weights).cpu()), n
        stable = torch.argsort(scores.float(), descending=True, stable=True)[:, :8]
        assert torch.equal(ids, stable), n
        expected = scores.float().gather(1, stable).softmax(1)
        torch.testing.assert_close(weights, expected, rtol=1e-5, atol=1e-6)
        boundary = scores.float().topk(9).values
        tied = boundary[:, 7] == boundary[:, 8]
        changed = (ids.sort(1).values != torch_ids.sort(1).values).any(1)
        assert not (changed & ~tied).any(), n
        results["rows"][n] = {
            "boundary_ties": int(tied.sum()),
            "torch_set_difference": int(changed.sum()),
            "max_weight_error": (weights - expected).abs().max().item(),
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
