# Run offline HSTU ranking

Use the [fixed-batch Ranker](../../../docs/design/feature/offline_ranking.md)
on one CUDA device. Install the repository's CUDA runtime, vLLM 0.36.0 and a
matching HSTU extension. The worker checks the head width and compute capability
before allocating weights. Run the commands from the repository root.

## Prepare a local checkpoint

The converter expects the MLCommons five-layer geometry, 86 dense tensors
and three 512-wide tables in `dense_dict`. The table keys are
`_item_embedding.weight`, `_user_embedding.weight` and
`_category_embedding.weight`. Set the vocabulary sizes to the actual table
row counts. The following example uses the default sizes.

```bash
python tools/model_converters/convert_hstu.py \
  --checkpoint training.pt --output-dir models/hstu \
  --item-vocab-size 4096 --user-vocab-size 1024 --category-vocab-size 128
```

Keep the generated `model.safetensors` and `config.json` together. The
converter preserves the checkpoint's `embedding_version`. Supply
`--embedding-version` if the source has no revision. Otherwise the converter
uses the source file's SHA-256 digest as its identity. Verify the training
table origin, ID mapping, time rules and category mapping separately.

For a development fixture, pass `--allow-synthetic-tables` during conversion
to fill missing tables with seeded random values. The converter records every
synthetic table in both files. Supply the same flag to the example to load
those assets. A legacy checkpoint without version metadata also needs that
opt-in. Never use these outputs as an accuracy baseline.

## Score candidates

```bash
python examples/offline_inference/ranking/offline_ranking.py \
  --model-path models/hstu --dataset processed_seqs.csv --uids 7,9 \
  --history-length 20 --candidate-length 4 --batch-size 1 \
  --top-k 3 --warmup-runs 2 --runs 10 --output-json ranking.json
```

The CSV requires `user_id` and `video_id` and accepts `action_weights`.
Use ASCII decimal digits for user IDs. Item and action cells hold JSON arrays
of integers or strings containing only ASCII decimal digits. The loader
concatenates rows for each selected user in file order and pads short action
arrays with zeros per row. Each user must supply at least
`history_length + candidate_length` items. The loader rejects shorter
sequences before starting the worker.

The first 20 items per user in this example form the history. The next four
are candidates. `--batch-size` repeats the requested users as a group. Only
the display step orders the candidates. Repeated IDs retain their original
positions. The JSON report includes an ordered input digest, batch geometry,
table metadata, end-to-end latency and throughput. It can contain user IDs
and local paths. Keep reports and model artifacts outside version control.

To generate deterministic requests, replace `--dataset ... --uids ...` with
`--num-users 2 --seed 0`. Generating input IDs never enables synthetic tables.

## Validate a deployment

Use a checkout containing both ranking test suites. Set `VLLM_GR_HSTU_MODEL`
to the local directory with the trained checkpoint. Set
`VLLM_GR_HSTU_REFERENCE` to a training reference JSON file.

```bash
python -m pytest --strict-test-levels --run-slow -rs \
  -m 'gpu_test and (l2 or l3 or l4 or l5)' tests/ranking \
  --junitxml=ranking-cuda.xml
```

The reference supplies `atol`, `rtol`, `top_k` and `scores`. For each of
the two single requests and their two ordered batches, include a flat score
array keyed by the concatenated request IDs in input order. Use the A and B
requests from the design guide or provide a two-element `requests` array
with `uid`, `history` and `candidate_ids` per row. Fix tolerances using the
training reference before running the comparison.

The device suite checks the synthetic kernel control, capacity recovery,
score and Top-K agreement, cancellation, and repeated close. It records
per-position errors and timing observations in the JUnit report. Timings
include the blocking score copy. A separate synchronized call measures
lookup, dense forward and copy stages. Measure peak memory and latency on
the actual deployment shapes before choosing limits.
