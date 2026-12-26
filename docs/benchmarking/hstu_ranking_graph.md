# HSTU ranking native graph testing

This guide covers performance and correctness checks for the native FULL CUDA
graph path of singleton `HSTUForCausalLM` ranking requests. It applies only to
the CUDA backend (`--device gpu`); `--enable-graph` rejects NPU devices and
batch sizes other than one.

## What graph mode changes

The offline HSTU ranking example exposes `--enable-graph`:

- Without the flag, the LLM runs eager (`enforce_eager=True`).
- With the flag, the LLM runs with `enforce_eager=False`,
  `cudagraph_mode=FULL`, and a prefill capture size equal to the actual prompt
  token count (`2 * history_length + candidate_length`).
- The prompt token count must fit `--max-model-len`; the CLI keeps
  `max_model_len` separate from the graph capture budget.
- The flag also passes the workload's candidate count as
  `hstu_ranking_graph.candidate_capacity`. Graph slots size their folded
  features from raw token capacity plus that candidate capacity, so candidate
  buffers are not padded to the full prompt length. A request with more
  candidates than the configured capacity fails loudly; rerun with matching
  `--candidate-length` or omit `--enable-graph`.

CUDA graphs reduce Python/kernel launch overhead in the captured prefill. They
do not remove model math, input preparation outside the graph, or the host work
needed to refresh static slot buffers. The benefit therefore depends on sequence
length: short histories can benefit meaningfully, while long histories spend
most of their time inside GPU compute and show a smaller end-to-end difference.

## Correctness gate before performance

Run one eager and one graph run with identical model, dataset or synthetic
seed, UIDs, history length, candidate length, and warmup. Compare:

- every returned candidate and its score (`top_candidates` in each output),
- per-run returned candidate counts,
- `ranking_graph_runtime.slot_hits`, `slot_misses`, and `unrefreshed_full_replays`.

For graph mode the runtime block must report `slot_misses == 0`,
`unrefreshed_full_replays == 0`, and `full_replays > 0` with the requested
prompt size in `full_replay_tokens`. `unrefreshed_full_replays` guards against
silently replaying stale inputs. The initialization dummy marks the captured
slot ready for warmup; a non-ranking warmup prepare (`last_prepare_state=absent`)
does not invalidate it. A ranking prepare with no matching
slot or missing required metadata is stale: it clears `slot_ready`,
increments `slot_misses`, and causes replay to raise a guard error with the
last preparation state instead of using stale buffers. A slot fill that fails
raises at prepare time. Do not treat a captured graph or `cudagraph_mode=FULL` alone as proof
that the benchmark used graph replay.

The captured attention kernel divides by the fixed slot divisor `S`; before
replay, the bridge scales the result by `S / L`, where `L` is the actual folded
sequence length including context. Validate that this restores eager scores on
at least two different `(history_length, candidate_length)` pairs and repeated
UIDs before relying on latency numbers.

## Performance protocol

Use the benchmark from the repository root on a pinned CUDA runtime:

```bash
python examples/offline_inference/ranking/offline_ranking.py \
  --model-path <converted-hstu-model> --device gpu --batch-size 1 \
  --history-length 256 --candidate-length 200 \
  --warmup-runs 10 --runs 100 --enable-graph \
  --output-json /tmp/hstu-graph-h256.json
python examples/offline_inference/ranking/offline_ranking.py \
  --model-path <converted-hstu-model> --device gpu --batch-size 1 \
  --history-length 256 --candidate-length 200 \
  --warmup-runs 10 --runs 100 \
  --output-json /tmp/hstu-eager-h256.json
```

Repeat the pair with `--history-length 2048`. Keep the same input identity and
do not compare different history lengths as if they were one workload.

The CLI brackets every timed `LLM.generate` call with `torch.accelerator`
synchronization on GPU (`timing_scope` in the JSON), so queued work cannot spill outside the timer.
Keep warmup outside the timed runs. Record at minimum:

- revision, GPU/runtime versions, model path, `history_length`, `candidate_length`,
- `prompt_tokens`, `warmup_runs`, `runs`, `enable_graph`,
- `batch_latency_ms.p50`, `p95`, and `min`, and `requests_per_second`,
- `capture_token_sizes` and all fields of `ranking_graph_runtime`.

A graph run with `full_replays == 0` is an eager measurement and must not be
reported as graph performance. Report both short and long histories; a single
long-history result can hide the launch-overhead benefit, and a single
short-history result overstates what users see on long prompts.

For each shape, repeat the eager/graph pair in at least three fresh runs. For
example, run graph then eager in round one, eager then graph in round two, then
graph then eager again. Report every round and a summary across rounds, not one
lowest sample: around 6 ms, startup state and run order can move a short-history
comparison by tens of percentage points.

Use `batch_latency_ms.p50` to show the typical latency and scheduling jitter,
and record `batch_latency_ms.min` (or `p10` when analyzing raw samples) as a
stable-state reference. Do not use one statistic for both claims: report all
three rounds with p50 and min, state which statistic supports each conclusion,
and avoid presenting a single p50 round as a stable speedup.

## Focused automated checks

Host-only checks that do not require CUDA model weights:

```bash
python -m pytest --strict-test-levels \
  tests/examples/offline_inference/ranking/test_offline_ranking.py \
  tests/v1/worker/test_hstu_ranking_graph_cpu.py
```

These cover CLI capture configuration, folded slot geometry, candidate
capacity enforcement, cached in-place refresh, the replay slot guard, and the
reported runtime delta. Real CUDA coverage still needs the kernel graph tests
and an A100/SM80 run; the SM100 rescaling branch is mocked on A100 and must be
verified separately on SM100 hardware when available.
