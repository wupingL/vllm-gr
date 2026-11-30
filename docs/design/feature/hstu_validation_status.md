# HSTU integration validation status

Recorded on 2026-11-27 for the working tree based on vLLM-GR
`main@a105884f`. This record includes the HSTU integration and the shared
scoring refactor. Accelerator inference remains pending.

## Implemented path

The offline example uses the vLLM native pooling engine on the V1 eager
runner. Each request encodes its entire history and candidate list. The V1
Worker binds request boundaries and candidate rows before the model
forward. The model descriptor is resolved through the native model
registries. Engine admission carries the model and selected capabilities
in the existing backend plan. Worker readiness attests the same plan.
The built-in Providers bind CUDA varlen or Ascend `mxrec.hstu_jagged` as
HSTU's scoring capability. The model uses its current Q/K/V directly,
then the shared token Pooler returns the candidate rows selected by HSTU.
The merged PD path uses a single device with TP=1.

The attention-free test model registers through the same interface. It
uses its own candidate row selector and returns raw scores, including
negative values. The host fixture exercises both Provider plans with a
stubbed native model and Pooler base.

The EngineArgs hook admits registered scoring models from checkpoint
configuration when GR-specific additional settings are omitted. It checks
the effective vLLM architecture before generating the scoring plan.

The [model registry](../../../vllm_gr/models/registry.py) owns model
descriptors. [Runner binding](../../../vllm_gr/v1/worker/runner_binding.py)
owns scoring capabilities and request-scoped batch metadata.
[Ranking](../../../vllm_gr/entrypoints/ranking.py) handles native pooling
transport. The HSTU descriptor resolves its candidate selector from the
[model package](../../../vllm_gr/models/hstu/__init__.py), and the model
constructs the shared token pooler directly.

The example runs with checkpoint weights or the native vLLM dummy loader.
The dummy route uses seed 42 by default and accepts the bundled two-layer,
two-head config with head dimension 256. The fixture only requires
`config.json`. See the [run guide](../../../examples/offline_inference/hstu/README.md).

## Integration baseline checks

| Check | Result |
| --- | --- |
| HSTU host contracts | 2 passed. Covers duplicate candidate order and reordered, variable-length request metadata with scope cleanup on exception. |
| Strict pytest collection of HSTU device smoke cases | 4 collected. CUDA and Ascend each have a random-weight case and a checkpoint case. |
| CUDA and Ascend random-weight smoke cases | 2 failed at import with `ModuleNotFoundError: No module named 'vllm'`. The model loader, accelerator operator, and pooling execution were not reached. |
| CUDA and Ascend checkpoint cases | Not executed. Matching checkpoints and compatible accelerator runtimes are required. |

The host uses Python 3.11 on Windows. The interpreter has no `vllm`,
`torch`, or `transformers`. Local device discovery reported an NVIDIA
GeForce GTX 1060. An Ascend device and operator runtime were unavailable.
Pytest reported a missing timeout plugin, and the source checkout used its
fallback version because the generated version module was absent.

```bash
python -m pytest -p no:cacheprovider -o addopts='' -q tests/contract/test_hstu_scoring.py
python -m pytest -p no:cacheprovider -o addopts='' --strict-test-levels \
  --collect-only -q tests/e2e/test_hstu_pooling_st.py
python -m pytest -p no:cacheprovider -o addopts='' -q tests/e2e/test_hstu_pooling_st.py \
  -k random --tb=short
```

## Shared scoring regression

Host coverage includes lazy model registration, duplicate and conflicting
identities, capability selection, Worker plan drift and readiness, reordered
variable-length batches, candidate row selection, and cancellation.

The focused host suite passed all 72 cases. An expanded run in the isolated
checkout passed 76 cases and reported 12 import-environment failures in
upstream contracts and import isolation. Those checks require the native
vLLM and Torch runtime.

```bash
python -m pytest --strict-test-levels -q \
  tests/contract/test_hstu_scoring.py tests/contract/test_scoring_registry.py \
  tests/platforms/test_backend_plan.py tests/platforms/test_runner_lifecycle.py
```

## Checkpoint-driven routing regression

All 83 cases in the focused host suite passed after the EngineArgs fix.
The route tests exercise the patched entry point with a stubbed upstream
config creator. They cover both Providers, omitted and explicit GR
settings, effective architecture mismatch, the second scoring model,
ordinary native runners, and explicit OneRec Beam admission.

Strict collection found six HSTU device cases. The matrix exercises
random weights with explicit pooling and automatic runner selection on
CUDA and Ascend, plus one checkpoint case per device. Native vLLM and
accelerator inference remain unverified in the local environment.

## Separate prefill and decode

The shared-directory V1 connector adds a producer stage and a consumer
stage. The producer publishes a complete, versioned history snapshot.
The consumer reads that snapshot and binds paged attention through its
CUDA or Ascend Provider. The candidate-only prompt keeps native pooling.
The smoke example starts two engines and compares the consumer's split
scores with merged scores. It uses a partial final page and duplicate
candidate IDs.

## Pending evidence

- Run the seeded dummy-weight smoke case separately on supported CUDA and
  Ascend environments with their HSTU kernels. Record the device, driver,
  runtime versions, dtype, operator library, and emitted candidate rows.
- Run the checkpoint cases and compare each candidate score with RecSDK
  using the same checkpoint, dtype, history, and candidate order. Cover
  variable-length batching, cancellation, Worker startup, and regression
  for OneRec Beam and ordinary pooling on the target runtime.
- Confirm RankMixer's checkpoint input width, feature encoding, padding,
  candidate row mapping, and device MoE support before registering the
  real RankMixer model.
- Verify PD split numerical parity with the actual CUDA and Ascend
  operators, including real checkpoint weights and cancellation.
- Native per-layer attention integration, TP greater than one, candidate
  parallelism, and Graph replay remain future milestones.

See the [implementation plan](hstu_implementation_plan.md) for the full
acceptance matrix and the [device smoke test](../../../tests/e2e/test_hstu_pooling_st.py)
for the current assertions.
