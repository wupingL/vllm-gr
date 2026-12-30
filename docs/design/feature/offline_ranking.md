# Offline HSTU ranking

`Ranker` scores a caller-supplied batch on one CUDA device in eager mode.
It returns one score per candidate position. The caller owns any sorting,
filtering and Top-K selection. This development path still needs validation
against training outputs and device memory measurements for the target shapes.

## Score a batch

```python
from vllm_gr.entrypoints.ranking import (
    GRModelRegistry,
    HSTUFeatures,
    Ranker,
    RankingBudget,
    RankingParams,
    RankingRequest,
)

model = "path/to/hstu"
assert GRModelRegistry.get_supported_tasks(model) == ("ranking",)
requests = [
    RankingRequest("A", HSTUFeatures(7, [(11, 1), (18, 2)]), [42, 17, 42]),
    RankingRequest("B", HSTUFeatures(9, [(21, 4)]), [8]),
]
budget = RankingBudget(
    max_batch_size=2,
    max_total_candidates=4,
    max_request_tokens=6,
    max_total_tokens=9,
    max_padded_tokens=12,
)
# This example opts in to different history and candidate lengths.
with Ranker(model=model, budget=budget, allow_mixed_batches=True) as ranker:
    rows = ranker.rank(requests, RankingParams())
    assert rows[0].candidate_ids == (42, 17, 42)
    assert len(rows[0].scores) == 3
    assert rows[1].request_id == "B"
```

For uniform batches, `Ranker(model=model)` is sufficient. Construct the
instance once and reuse it. Each request needs a unique nonempty string ID,
one integer UID, an ordered sequence of `(item_id, action_mask)` events and
at least one candidate. Pass the raw action bit mask. The adapter checks each
bit against `action_weights`. A history can be empty. User and item IDs must
index the respective tables. Category IDs use the item ID modulo the category
vocabulary size. The user gate compares the number of history events plus
candidates with `user_embedding_min_length`. History timestamps advance by two
per event and candidates use the last history timestamp, or zero for empty
history. Verify those rules against the training pipeline.

## Loading and isolation

The GR registry reads the local `config.json` pair `model_type="hstu"` and
`architectures=["HSTUForCausalLM"]`. It derives the task from `mode_type`.
Capability discovery needs neither a device nor a weight file. The registration
selects the model adapter, loader, device and required operation. Simple models
can register an adapter and a model with `forward_ranking(inputs)` directly.

For these models, the generic Torch worker moves existing input tensors to
the selected model device before the forward pass. It traverses dataclass
fields, mapping values, lists and tuples, including named tuples. Mapping
keys and the session's host snapshot stay unchanged. With no device
selected, the worker passes the prepared inputs through as supplied.
The HSTU worker skips this traversal. Its provider creates tensors from
packed host metadata on the device that holds the embedding tables.

The HSTU loader requires vLLM 0.36.0 and the CUDA HSTU extension. Use FP16 or
BF16. The worker checks the selected device, head width and a known attention
result before allocating weights. It materializes a single copy of the model
from `model.safetensors`, runs a private warmup and measures remaining device
memory. The single-device linear layers need no process groups. The worker
does not construct EngineCore, a native scheduler, a sampler, a persistent KV
cache or a graph runner. Ranking installs no global hooks or native task
types. Generation, Beam search, embedding and similarity scoring retain their
own entrypoints.

Use a complete dense checkpoint with item, user and category weights. The
table declarations and the checkpoint metadata must agree on
`embedding_version`. Both files record the names in `synthetic_tables`.
The loader rejects missing tensors, incompatible shapes, inconsistent
versions and `use_random_model`. Only for local development, use
`allow_synthetic_tables=True` for explicitly synthetic or legacy unversioned
tables. The flag never creates missing weights or ignores a version mismatch.
A version string alone cannot establish how a table was trained.

## Batch ownership and memory

The pipeline validates a private snapshot, reserves one slot per instance
and never waits to fill, splits or reorders the batch. With history length
`H` and candidate count `C`, the sample has three layouts.

| Consumer | Row offsets | Candidate indices |
| --- | --- | --- |
| Item and category vectors, H + C | 0, 5, 7 | 2, 3, 4, 6 |
| Backbone including context, 1 + H + C | 0, 6, 9 | 3, 4, 5, 8 |
| Compact scores, C | 0, 3, 4 | 0, 1, 2, 3 |

The model checks metadata before lookup. The provider references the loaded
tables. The dense module uses the original lookup vectors for the item branch
and the corresponding backbone states for the user branch. A single forward
and a blocking host copy complete before delivery.

The adapter bounds `H + C` by `max_position_embeddings`, falling back to
`num_position_buckets`. The legacy `max_seq_len` supplies the position limit
when present. In `RankingBudget`, the token counters include the context.
Padded tokens equal batch size times the longest backbone row. The two byte
limits, `max_feature_bytes` and `max_workspace_bytes`, apply to estimated
vectors and temporary storage. Omitted limits add no per-dimension cap.
The HSTU worker also checks the combined estimate against the free bytes
observed after warmup. Kernel workspaces, allocator overhead and later
allocations by other workloads require additional headroom. Measure peaks
before selecting deployment limits.

By default all HSTU rows must share the same `(H, C)`. The original attention
divisor is `max(H) + max(C) + 1`. Rows shaped `(8, 1)` and `(2, 7)` each use
10 alone and 16 together. Enable `allow_mixed_batches=True` for controlled
comparisons with a matching training reference. Always compare each batch
composition separately.

## Errors, cancellation and shutdown

- An empty `rank([])` returns an empty list. Invalid rows and exceeded limits
  raise `RankingValidationError` or its subclass `RankingBudgetError` before
  submission. A busy instance raises retryable `RankingBusyError`.
- A failed lookup, forward, copy or result check raises `RankingExecutionError`.
  No row is published until every live score is finite and all keys,
  candidates and offsets agree. A failed call releases the slot.
- `session = ranker.submit(requests)` runs a nonempty batch synchronously.
  Call `session.cancel(0)` before `ranker.wait(session)` to suppress delivery of
  row A. It retains its IDs with status `cancelled` and `scores=None`. B still
  reads score interval `[3, 4)`. Cancellation never changes model inputs.
  Calling `session.close()` discards an unclaimed result.
- The context manager calls `shutdown()` on exit. Shutdown stops admission,
  drains active work and releases the model. Concurrent shutdown calls
  serialize cleanup. If worker cleanup raises, admission stays closed and
  another `shutdown()` can retry cleanup. After success, shutdown is a no-op.

## Migration and rollback

Replace the old token pairs, candidate suffix, sampling parameters and
`generate` call with structured requests. Read `RankingOutput.scores`
directly. The former scheduler, request-table bridge, CUDA runner wrapper
and logprob transport have no role in this path. The unmerged ranking hooks
from the model and engine prototypes are absent from the runtime inventory.

Keep a known-good application revision, model assets and ordered reference
batch together. If routing, numerical checks, capacity or cleanup regress,
stop submissions, drain the instance, restore that bundle and rerun the
reference batch and ordinary inference checks. If this is the first deployment,
withdraw the ranking entrypoint. Do not reroute failed calls through generation
or similarity scoring.
