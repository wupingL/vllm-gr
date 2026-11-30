# HSTU integration implementation plan

Integrate Dense HSTU candidate scoring into vLLM-GR. The first milestone
uses one accelerator, the V1 eager runner, merged prefill and decode (PD),
and native token pooling. Run the same functional cases on CUDA and Ascend.

## Source and target revisions

| Role | Revision and files |
| --- | --- |
| Model and kernel source | RecSDK `hstu_graph@76e15a97`. Under `inference/vllm_gr`, use `hstu.patch` for Dense HSTU and CUDA, `vllm_ascend0.23.0.patch` for Ascend, and `run/hstu` and `run/utils/model_utils.py` for the driver and request contract. |
| Integration target | vLLM-GR `main@a105884f`, vLLM `0.30.0`, and vLLM-Ascend `0.30.0rc2`. |
| Design references | `vllm-gr-back@86a7a2b` on `integrate-recsdk-models` for model registration, conflicts, and capability probes. Use its `docs/recsdk/omni_style_architecture_guide.md` and `vllm-omni@706f1dd` for single-stage deployment, platform Worker binding, and the native pooling pattern. |

## First milestone

- Port the latest RecSDK item/action encoding, shared embeddings, positional
  embeddings, merged UVQK projection, full-width normalization, row-parallel
  output projection, SiLU gating, residual, optional FFN, and sigmoid score
  head. Preserve checkpoint parameter mappings, tensor shapes, embedding
  fusion, and UVQK transpose and sharding rules. Limit the first milestone
  to TP=1 and record checkpoint loading evidence.
- Register `HSTUConfig` and `HSTUForCausalLM` through the plugin and native
  registries. Resolve the model in cold starts and spawned Workers.
- Encode history and candidates through the shared HSTU frontend. Carry
  candidate counts in `PoolingParams.extra_kwargs` and run
  `AsyncLLM.encode()` with `token_classify`. The native Pooler returns the
  candidate scores in request order through `pooler_output`. Each row carries
  `candidate_index`, `item_id`, and `score`. Duplicate IDs retain their
  original positions. The score head applies sigmoid once.
- Bind attention metadata from the scheduled request order in the existing
  V1 Worker hooks. For request lengths 8 and 13 with 2 and 3 candidates,
  attention offsets are `[0, 8, 21]` and pooling selects rows `[6, 8)` and
  `[18, 21)`. Require complete prompts and disable chunked prefill,
  prefix caching, and graphs.
- Use `hstu_attn` as the shared operator interface. Resolve CUDA varlen
  attention or Ascend `mxrec.hstu_jagged` through the active platform
  Provider. Keep offsets, dtypes, masks, scaling, and kernel arguments
  specific to each device. In the first milestone, attention consumes the
  current Q/K/V directly. Validate each operator against a device-specific
  reference before enabling paged attention.

## Delivery stages

| Stage | Work | Completion criterion |
| --- | --- | --- |
| S0. Establish a reference | Pin revisions, checkpoint SHA, sanitized input, backend, dtype, offsets, candidate counts, and tolerance. Capture candidate scores from RecSDK stage 2 eager through the latency driver's `prompt_logprobs` output and decoder. | At least one reproducible reference. Record any independent eager reference and any missing RecSDK comparison. |
| S1. Port and register the model | Use the latest RecSDK model and checkpoint mapping. Register the model and configuration through the plugin and defer device kernel imports. | Cold and spawned processes resolve the same class. Duplicate registration is safe, conflicts fail explicitly, and TP=1 matches the reference. |
| S2. Verify native pooling | Exercise the single-device offline entry point with seeded dummy weights first. Run one request, a variable-length batch, and a cancellation through the native output path. | Candidate shapes, order, and terminal results match the request. Repeat after connecting the real HSTU operator in S3. |
| S3. Connect attention | Route CUDA and Ascend through the HSTU attention interface. Validate request lengths and metadata in existing V1 Worker hooks. Use scoring-specific admission and readiness to bind the services declared by the selected model. | Both operators execute with their expected ABI. Invalid kernel or metadata states fail explicitly. OneRec Beam and ordinary pooling regression tests pass. |
| S4. Share preprocessing and postprocessing | Reuse common pooling transport and result handling across scoring models. Keep feature encoding and candidate row selection in each model adapter. Reuse each adapter across the supported frontends. | The same model's input and output contracts hold across supported entry points. Examples and tests reuse the same ranking path. |
| S5. Validate both devices | Run identical functional checks on CUDA and Ascend with dummy and real weights. Use pytest `gpu_test` and `npu_test` markers under the existing level runner. Run performance separately through the existing benchmark scenario conventions. | Both devices pass single-card V1 eager merged-PD scoring against matching-weight references. Record operator and end-to-end evidence. Validate TP and Graph replay against eager independently. |
| S6. Extend PD and candidate parallelism | Port RecSDK stage 0/1 paged KV semantics through the current KV Connector contract. Add candidate-partition scoring and merge outputs by original candidate index. | PD split and candidate parallel results agree with merged single-card results. Cover cache misses, page boundaries, version mismatches, retries, cancellation, and rank failures. |

S2 and S3 can proceed together. Finish both device baselines before enabling
device optimizations. Verify TP, Graph replay, paged KV, PD split, and
candidate parallelism independently.

## Extension to multiple scoring models

Keep the HSTU model, checkpoint format, native pooling path, and current
validation target as the compatibility baseline. The table records the
initial implementation and the shared scoring design. See the
[validation status](hstu_validation_status.md) for implemented behavior
and executed checks.

### Changes to the HSTU integration boundary

| Layer | Initial HSTU implementation | Shared contract and model responsibilities |
| --- | --- | --- |
| Registration | Plugin startup calls `register_hstu()` directly. | Register scoring models through a small descriptor keyed by checkpoint architecture and model type. Store lazy model and config targets, execution constraints, and required capabilities. Keep native `AutoConfig` and `ModelRegistry`. Check identifier conflicts before registration and make repeated registration of the same owner safe. |
| Runtime | The shared execute wrapper and both device forward wrappers branch on `model_type == "hstu"`. | Select the scoring execution path once at engine admission. The existing V1 Worker hooks can invoke one scoring adapter from the admitted plan. The adapter obtains boundaries in actual native request order, validates complete prompts where the plan requires them, and scopes metadata to the current forward. Plain vLLM execution and OneRec Beam retain their current dispatch paths. |
| Request and result | HSTU's metadata key, item/action pairing, candidate count validation, and candidate tail slicing span the frontend, Worker, and Pooler. | Share the native pooling transport, request identity, batch offsets, and the result checks for candidate count, order, duplicate IDs, and finite scores. Each model adapter owns feature encoding, input validation, padding rules, and which output rows represent candidates. Keep the HSTU public offline entry point as a compatible wrapper. Use model-provided row positions when the model layout requires them. |
| Model | HSTU owns jagged inputs, gated attention, its score head, and checkpoint transformations. | Keep one model package per family with its own config, encoding, forward, checkpoint mapping, and Pooler or row selection policy. Compose the small shared scoring contract with native vLLM model interfaces. Preserve parameter names and model-specific score semantics. |
| Platform | HSTU resolves its CUDA or Ascend jagged kernel through the active Provider. | Carry the scoring model and its required capabilities through the existing `BackendPlan`, Worker binding, and readiness path. Resolve device implementations through the Provider. Bind HSTU jagged attention only for models that declare it. RankMixer declares its MoE requirements and has no attention dependency. |

Use the older integration branch as a reference for descriptor validation
and use the vLLM-Omni registry and pooling stage as references for lazy
registration and separation between model, input adapter, and runtime.
Reuse the target checkout's native Scheduler and Provider contracts. Keep
the plan serializable across spawned processes and validate that the Worker
resolved the same entry and capabilities. The existing Worker binding
discovers Beam attention layers. Bind the HSTU scoring capability through a
separate scoring service. See [plugin startup](../../../vllm_gr/plugin.py),
[V1 execution hook](../../../vllm_gr/v1/worker/model_runner_common.py),
[engine admission](../../../vllm_gr/platforms/planning.py),
[Worker binding](../../../vllm_gr/v1/worker/runner_binding.py),
and [BackendPlan](../../../vllm_gr/config/backend_plan.py).

### RankMixer as the second implementation

- RecSDK's `rankmixer.patch` expects a fixed-length input row per request,
  uses token mixing and position-specific MoE, and returns one raw score
  row per input position after output normalization. Validate its
  `FusedMoE` routing and activation against the target runtime on each
  device. Preserve raw scores and use model-specific assertions for score
  ranges. HSTU's sigmoid is part of its own model.
- Confirm the trained checkpoint's input contract with an independent
  eager reference. The RecSDK launcher describes `1848 + 200 = 2048`,
  while its driver uses `generate_request()`, which interleaves each
  history item and action before appending candidates. A populated
  1848-event history would therefore produce `2 * 1848 + 200 = 3896`
  tokens. Confirm the intended units, padding or truncation policy, pad
  ID, and candidate row indices before enabling the adapter.
- Validate each request's length, derive its model rows from native
  request boundaries, and apply any checkpoint-approved padding to each
  request before stacking. Validate isolation with two requests of
  different source history lengths, distinct features, and repeated
  candidate IDs.

### Refactoring sequence and exit criteria

1. Freeze HSTU's current request and output behavior with contract tests.
   Run the seeded HSTU device smoke baseline as compatible environments
   become available and retain its outputs for comparison.
2. Introduce shared model registration, explicit scoring admission, and
   the request-scoped Worker and pooling contracts. Migrate HSTU through
   them. Preserve its public offline interface and checkpoint behavior,
   and keep CUDA and Ascend operator ABIs under `hstu_attn`.
3. Use a small attention-free test model to verify that a second scorer
   can register and execute through the shared route without loading the
   HSTU kernel. Cover duplicate registration, unknown capabilities,
   engine and Worker mismatch, startup warmup, two-request ordering,
   cancellation, and context cleanup. Recheck native pooling and OneRec
   Beam regression cases.
4. Add the real RankMixer through its descriptor, adapter, model, and
   fixtures. Keep shared Worker, Scheduler, and plugin startup code
   model-agnostic. Run
   HSTU and RankMixer with fixed-seed dummy weights and then real weights
   on supported devices. Compare each with its matching reference.

## Checkpoint configuration routing

### RecSDK reference

RecSDK registers the Hugging Face config class by `model_type` and the model
class by `architectures`. Its HSTU and RankMixer config classes both set
`is_generative_recommend_model`, which selects common recommendation
Runner behavior. The HSTU driver also requests `HSTU_ATTN` explicitly.
Request metadata supplies the stage for preparing history, scoring
against cached history, or scoring a complete prompt. Ascend HSTU
attention uses the requested backend and attention metadata to select
the jagged prefill or paged decode path. The model identity, runtime
capability, and request stage serve distinct purposes.

### Scoring admission at the engine entry point

The registry recognizes a registered scorer from
`hf_config.model_type` and `hf_config.architectures`, and the Worker
binds the scorer and its capabilities from `BackendPlan`. The original
early return in the [EngineArgs hook](../../../vllm_gr/engine/arg_utils.py)
skipped plan generation for callers without GR-specific `additional_config`.
A host fixture reproduced the missing-plan error at the Worker.

After native config creation, `scoring_model_for_config()` checks the
checkpoint identity against the effective `ModelConfig.architecture`.
The hook admits a scoring plan for a registered scorer before returning,
including when `additional_config` is absent or empty. The explicit GR
configuration path retains its normalization and conflict checks.
Ordinary vLLM models follow the native return path.

Retain explicit V1 eager, complete-prompt, and single-device options in
the [HSTU example](../../../examples/offline_inference/hstu/rank_candidates.py).
The device smoke matrix covers explicit `runner=pooling` and the vLLM
registry's automatic pooling selection with `runner=auto`. Apply any future
automatic engine defaults before vLLM derives scheduler and cache configuration.

### Routing and extension contract

| Checkpoint or engine inputs | Admitted execution |
| --- | --- |
| `hstu` and `HSTUForCausalLM` | Native scoring pooling. The HSTU adapter supplies candidate rows. The Provider binds `hstu_jagged_attention` to CUDA varlen or Ascend jagged. |
| `rankmixer` and `RankMixerForCausalLM`, after registration | Native scoring pooling. The RankMixer adapter supplies fixed-length inputs and candidate rows. The Provider validates the model's MoE requirements. |
| Explicit OneRec Beam configuration | Existing GR Beam admission. The serving configuration selects Beam when OneRec uses an upstream architecture shared by other models. |
| Standard vLLM model with no GR configuration | Native generation or native pooling as selected by vLLM. |

Keep the checkpoint JSON as the model identity and shape contract.
Resolve the lazy model, candidate selector, and required capabilities
from its registered descriptor. Pin the resulting identity and Provider
implementation in `BackendPlan` before workers start. CUDA and Ascend
Worker hooks continue dispatching through the bound service.

Retain the current HSTU frontend as the compatibility entry point. When
the second production scorer is ready, add a model request adapter to its
descriptor and let the shared scoring frontend use the already resolved
model entry. Each adapter owns feature encoding, candidate positions,
and padding. Bind the current execution plan to merged PD. When separate
PD is implemented, validate the request stage against the admitted
capabilities before dispatching jagged or paged execution.

### Routing acceptance tests

1. Exercise the patched `EngineArgs.create_engine_config()` with HSTU and
   absent, empty, and explicit GR `additional_config`. Check that a plan
   reaches the Worker in each compatible case.
2. Test the resolved vLLM architecture, mismatched model identity,
   explicit incompatible runner, unavailable device capability, plan
   round-trip, and Worker drift. Verify vanilla vLLM and OneRec Beam
   through the same EngineArgs entry point.
3. Run the HSTU dummy checkpoint example on CUDA and Ascend with the
   checkpoint's existing JSON and the single-card V1 eager options.
   Repeat with real weights and compare candidate scores to the reference.
4. Use the attention-free fixture to verify the second model dispatch.
   Register the real RankMixer after confirming its checkpoint input
   contract and device MoE implementation.

## Acceptance and evidence

The first PD split path uses the V1 `HSTUKVConnector` and a shared
safetensors directory. Prefill pools one completion row after publishing
the history snapshot. Decode reads the handle and scores only candidate
tokens against transferred KV, using the CUDA or Ascend paged operator.
The storage and page buffers are model-owned. The native scheduler
continues to schedule complete pooling prompts for each stage. See the
[HSTU run guide](../../../examples/offline_inference/hstu/README.md) for
engine roles and the merge parity example.

| Level | Required checks |
| --- | --- |
| L1 contracts | Registration, input validation, duplicate candidates, reordered variable-length metadata, invalid modes, and compatibility with ordinary pooling and Beam. |
| L2 device | TP=1 checkpoint mapping and per-device operator comparisons with a matching reference and dtype-specific tolerance. |
| L3 end to end | One card per platform, V1 eager, PD merged, native pooling, variable-length batches, duplicate candidates, cancellation, and spawned Workers. Run dummy weights before comparing real weights. |
| Later milestones | Actual Graph replay, TP equivalence, paged KV and PD split consistency, and candidate-parallel output order. Track correctness and performance separately. |

See the [run guide](../../../examples/offline_inference/hstu/README.md)
and [validation status](hstu_validation_status.md).
