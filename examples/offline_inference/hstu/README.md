# Offline HSTU candidate ranking

Use the CUDA or Ascend environment supported by this vLLM-GR checkout.
Provide the HSTU CUDA jagged
kernel package or the Ascend mxrec HSTU operator library. The Ascend path accepts
`LIBHSTU_NPU_API_SO` and `LIB_FBGEMM_NPU_API_SO_PATH` for operator registration.

Run the example from the repository root in the prepared environment.

### Random weights

Use vLLM's dummy loader with a fixed seed (42), as in RecSDK. The bundled
configuration keeps the RecSDK head dimension of 256 and uses two layers and
two attention heads to reduce memory use. The directory only needs a
`config.json`.

```bash
VLLM_USE_V2_MODEL_RUNNER=0 python examples/offline_inference/hstu/rank_candidates.py \
  --model examples/offline_inference/hstu/dummy_model --load-format dummy \
  --item-vocab-size 1024 --action-vocab-size 128
```

For the full RecSDK HSTU configuration, point `--model` to
`run/model_config/hstu_config` in the RecSDK inference tree and set the vocab
sizes to 100000 and 1024. Keep `--load-format dummy` to use random weights.

### Checkpoint weights

Point `--model` to a Dense HSTU checkpoint directory and use the default
`--load-format auto`.

```bash
VLLM_USE_V2_MODEL_RUNNER=0 python examples/offline_inference/hstu/rank_candidates.py \
  --model /path/to/dense-hstu --item-vocab-size 100000 --action-vocab-size 1024
```

Adjust the vocab sizes to match the checkpoint. Use the native device visibility
setting to select one CUDA GPU or Ascend NPU. The example uses complete-prompt
ranking (PD merge), eager execution, TP=1, and native pooling. Since each
request evaluates its full history and candidates, HSTU's jagged path consumes
the current K/V directly. It emits scores in candidate order, including
duplicate item IDs.

The random-weight device smoke cases in `tests/e2e/test_hstu_pooling_st.py` run
without a checkpoint and cover explicit `--runner pooling` and automatic
`--runner auto`. vLLM-GR admits the scoring plan from the registered model
configuration in both cases. Select `-m gpu_test` or `-m npu_test` and `-k random`.
Set `VLLM_GR_TEST_HSTU_MODEL` to also enable the checkpoint cases. These cases
validate output shape, score range, and candidate order including duplicate IDs.
Numerical parity requires an independent RecSDK reference with matching
weights and input.

### Separate prefill and decode

Add `--pd-split` to the random-weight command to run two separate engines
sequentially. The producer writes all layers of history KV and shuts down.
The consumer reads the returned history handle, scores the candidate-only
prompt with paged attention, and checks the resulting scores against PD
merge on the same consumer. The input crosses a 32-token page boundary
and includes duplicate candidates.

Applications can keep the engines running separately and call
`history_transfer_config(cache_dir, cache_version, "kv_producer")` and
`history_transfer_config(cache_dir, cache_version, "kv_consumer")`.
Use `prefill_history()` and pass its result to `rank_from_history()`.
`kv_both` enables both stages for one engine, which also accepts ordinary
merged requests. Set block size to 32 or 64 and use the same model weights,
dtype, vocabulary, and version ID for both engines.

The connector uses a trusted shared directory that supports hard links and
publishes each complete safetensors snapshot atomically. The caller owns
retention and removes snapshots after all readers finish. Retry prefill
with a fresh handle through `prefill_history()`. Missing, incompatible,
or incomplete snapshots fail the decode. A cancelled request may leave a
published snapshot, so clean up expired files as part of directory
retention. The example scopes all snapshots to a temporary directory.

The device smoke suite selects this path with `-k "pd and split"`.
Host tests exercise page packing and cache storage
with CPU tensors. Device parity requires the real CUDA or Ascend
paged attention operator.

See the [implementation plan](../../../docs/design/feature/hstu_implementation_plan.md)
and [validation status](../../../docs/design/feature/hstu_validation_status.md).
