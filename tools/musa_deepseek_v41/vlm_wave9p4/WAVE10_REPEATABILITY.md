# Wave 10: checking repeatability

Use the native DeepSeek-V4.1 Flash VLM engine, the matching Wave 10 assets
and an idle, single-node eight-card service. Rebuild the engine; copying the
launcher alone does **not** fix the FP32 selector or the cache manager.

The launcher defaults are:

- `XLLM_DSV41_W5Q_MULTIBLOCK_SELECT=1`: use the multiblock kernel only
  when the score producer guarantees BF16-representable values. A tensor
  stored as FP32 is not itself a guarantee. Otherwise use full FP32 selection.
- `XLLM_DSV41_W9G_SELECT_NOSORT=0`: keep the selected columns in stable
  index order. The same set in a different order can change attention.
- `XLLM_DSV41_ALIGN_PREFIX_TO_CHUNK=1`: with bounded replay, restore at most
  the first complete prefill chunk. Preserve the replay tail and check SWA
  history. Even an aligned second hit can change a continuation at 32K.
  A partial hit can otherwise change the shape of quantized prefill.
  This can lower cache hit rate and throughput. Setting it to `0` permits
  finer hits **without** guaranteeing cold/warm agreement.

These switches are read at startup. Restart all ranks between variants.
Do not compare different chunk sizes as if they were the same computation.

## Test a new service

From this directory, in a configured MUSA runtime, set `MODEL`,
`XLLM_BIN_DIR`, `HOST_IP`, `LOG_DIR`, and free `PORT` and `MASTER_PORT`.
Use a fresh log directory and keep it for comparison.

```bash
MODEL="$MODEL" XLLM_BIN_DIR="$XLLM_BIN_DIR" \
  bash start_vlm_wave10_28c_musa4310.sh "$LOG_DIR" "$HOST_IP" "$PORT" "$MASTER_PORT"
```

For the first client below, use Python 3.10+ and a trusted local copy of
the 2026-12-14 reproducer (`KIT`, containing `replay_full.py`), with its
matching workload and images (`BUNDLE`). Neither is included here. Do not
send any other workload between startup and the consecutive pairs.

```bash
URL="http://$HOST_IP:$PORT/v1/chat/completions"
python3 check_cold_warm_pairs.py --kit "$KIT" --bundle "$BUNDLE" \
  --url "$URL" --rows 32 --out "$LOG_DIR/pairs.jsonl"
```

The client takes the first requested rows in replay order among the first
four workers. It sends each greedy payload twice consecutively, with no
logprobs, synthetic warmup or intervening requests. The first send of a
later row can share a prefix from earlier rows. Inspect both `cached` values;
a match is not evidence of a cold start for every row. The client checks
a nonempty response and equality of the full assistant message, finish
reason and generated length. It exits nonzero on failure. The JSONL file
must not already exist. Compare the request hashes before comparing runs.

Run the kit's other checks separately. The interleaved logprobs check
does a per-row warmup and is not a substitute for the first test.

```bash
bash "$KIT/run_w5q_dual.sh" --bundle "$BUNDLE" --url "$URL" \
  --out "$LOG_DIR/repeat" --rows 8 --expect clean
bash "$KIT/run_strict_qa.sh" --bundle "$BUNDLE" --url "$URL" \
  --out "$LOG_DIR/qa" --runs 10 --expect clean
bash "$KIT/run_timeout.sh" --bundle "$BUNDLE" --url "$URL" \
  --out "$LOG_DIR/c16" --concurrency 16 --rows 4632 --timeout 90 --expect clean
```

These checks address different failure modes. A clean C16 replay does not
prove repeatability. Matching messages do not prove bitwise equality of
all logits or establish the accuracy of unrelated prompts.

## Check long prompts after the regular workload

Keep the default `PREFILL_CHUNK=16384`. After the ordinary pairs and the
interleaved check, run these boundary rows on the same instance. Request
history matters: a fresh service can miss failures seen after cache reuse.
The tool accepts explicit IDs from all workers and preserves their order.

```bash
python3 check_cold_warm_pairs.py --kit "$KIT" --bundle "$BUNDLE" \
  --url "$URL" --out "$LOG_DIR/boundaries.jsonl" \
  --row-ids row-001551 row-003219 row-001702 row-001324 \
            row-001439 row-004304 row-001414 row-001196 \
            row-003133 row-001144 row-004426 row-002444 \
            row-004056 row-002936 row-001893 row-002935
```

For strict mode check both signatures and actual cache depths. A hit
greater than 16384 with the default chunk size means that the strict
policy was not effective. Keep the 4K variant out of acceptance: it has
also failed repeatability with prefix caching disabled.
